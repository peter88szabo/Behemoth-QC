//! Small, exact second-order chain rule for the local coordinates of
//! a dispersion term. A pair needs at most five variables, a triplet
//! six. The Hessian is the true derivative, with no Taylor factor 1/2.
//! Cartesian projection and the global charge response are separate.

use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Jet<const N: usize> {
    pub v: f64,
    pub d: [f64; N],
    pub h: [[f64; N]; N],
}

impl<const N: usize> Jet<N> {
    /// Constant parameter, with all coordinate derivatives zero.
    pub fn constant(v: f64) -> Self {
        Self {
            v,
            d: [0.; N],
            h: [[0.; N]; N],
        }
    }
    /// Independent local variable in slot i, in the units of the model.
    pub fn variable(v: f64, i: usize) -> Self {
        let mut u = Self::constant(v);
        u.d[i] = 1.;
        u
    }
    /// Chain rule for a univariate function with value, slope and curvature.
    pub fn map(self, v: f64, d1: f64, d2: f64) -> Self {
        let mut y = Self::constant(v);
        for i in 0..N {
            y.d[i] = d1 * self.d[i];
            for j in 0..N {
                y.h[i][j] = d1 * self.h[i][j] + d2 * self.d[i] * self.d[j];
            }
        }
        y
    }
    /// Lift this local derivative into a larger system of independent
    /// coordinates. Map entries designate output slots, not atom indices.
    pub fn lift<const M: usize>(self, slots: [usize; N]) -> Jet<M> {
        let mut y = Jet::constant(self.v);
        for (i, &p) in slots.iter().enumerate() {
            y.d[p] += self.d[i];
            for (j, &q) in slots.iter().enumerate() {
                y.h[p][q] += self.h[i][j];
            }
        }
        y
    }
    /// Scalar exponential, including the outer product of argument slopes.
    pub fn exp(self) -> Self {
        let y = self.v.exp();
        self.map(y, y, y)
    }
    /// Positive square root, used only inside a regular distance domain.
    pub fn sqrt(self) -> Self {
        let t = self.v.sqrt();
        self.map(t, 0.5 / t, -0.25 / (t * self.v))
    }
    /// Real power at a strictly positive base. The other linear and
    /// constant cases are exact even at zero.
    pub fn powf(self, a: f64) -> Self {
        if a == 0. {
            return Self::constant(1.);
        }
        if a == 1. {
            return self;
        }
        let y = self.v.powf(a);
        self.map(
            y,
            a * self.v.powf(a - 1.),
            a * (a - 1.) * self.v.powf(a - 2.),
        )
    }
    /// Integer powers permit signed bases and a quadratic at the origin.
    pub fn powi(self, a: i32) -> Self {
        if a == 0 {
            return Self::constant(1.);
        }
        if a == 1 {
            return self;
        }
        let p = a as f64;
        self.map(
            self.v.powi(a),
            p * self.v.powi(a - 1),
            p * (p - 1.) * self.v.powi(a - 2),
        )
    }
    /// Differentiate the very same A&S 7.1.26 polynomial used by the
    /// EEQ and D4 energy and gradient. The branch at zero follows erf.
    pub fn erf(self) -> Self {
        use crate::numeric::erf::{erf, erf_derivative, erf_second_derivative};
        self.map(
            erf(self.v),
            erf_derivative(self.v),
            erf_second_derivative(self.v),
        )
    }
    /// Inverse on the nonsingular local branch.
    fn recip(self) -> Self {
        let y = self.v.recip();
        self.map(y, -y * y, 2. * y * y * y)
    }
}

impl<const N: usize> Add for Jet<N> {
    type Output = Self;
    fn add(mut self, b: Self) -> Self {
        self.v += b.v;
        for i in 0..N {
            self.d[i] += b.d[i];
            for j in 0..N {
                self.h[i][j] += b.h[i][j]
            }
        }
        self
    }
}
impl<const N: usize> Mul for Jet<N> {
    type Output = Self;
    /// Product rule with both orders of the two first derivatives.
    fn mul(self, b: Self) -> Self {
        let mut y = Self::constant(self.v * b.v);
        for i in 0..N {
            y.d[i] = self.d[i] * b.v + self.v * b.d[i];
            for j in 0..N {
                y.h[i][j] = self.h[i][j] * b.v
                    + self.v * b.h[i][j]
                    + self.d[i] * b.d[j]
                    + b.d[i] * self.d[j];
            }
        }
        y
    }
}
impl<const N: usize> Neg for Jet<N> {
    type Output = Self;
    fn neg(self) -> Self {
        self * (-1.)
    }
}
impl<const N: usize> Sub for Jet<N> {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self + (-b)
    }
}
impl<const N: usize> Div for Jet<N> {
    type Output = Self;
    fn div(self, b: Self) -> Self {
        self * b.recip()
    }
}
impl<const N: usize> Add<f64> for Jet<N> {
    type Output = Self;
    fn add(mut self, b: f64) -> Self {
        self.v += b;
        self
    }
}
impl<const N: usize> Sub<f64> for Jet<N> {
    type Output = Self;
    fn sub(self, b: f64) -> Self {
        self + (-b)
    }
}
impl<const N: usize> Mul<f64> for Jet<N> {
    type Output = Self;
    fn mul(mut self, b: f64) -> Self {
        self.v *= b;
        for i in 0..N {
            self.d[i] *= b;
            for j in 0..N {
                self.h[i][j] *= b
            }
        }
        self
    }
}
impl<const N: usize> Div<f64> for Jet<N> {
    type Output = Self;
    fn div(self, b: f64) -> Self {
        self * b.recip()
    }
}
impl<const N: usize> Add<Jet<N>> for f64 {
    type Output = Jet<N>;
    fn add(self, b: Jet<N>) -> Jet<N> {
        b + self
    }
}
impl<const N: usize> Sub<Jet<N>> for f64 {
    type Output = Jet<N>;
    fn sub(self, b: Jet<N>) -> Jet<N> {
        (-b) + self
    }
}
impl<const N: usize> Mul<Jet<N>> for f64 {
    type Output = Jet<N>;
    fn mul(self, b: Jet<N>) -> Jet<N> {
        b * self
    }
}
impl<const N: usize> Div<Jet<N>> for f64 {
    type Output = Jet<N>;
    fn div(self, b: Jet<N>) -> Jet<N> {
        b.recip() * self
    }
}
