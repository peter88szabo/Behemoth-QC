//! A small dense bivariate polynomial in the elliptic coordinates `xi`, `eta`.
//!
//! The two-centre integrand, once the exponential is factored out, is a product
//! of six elementary factors:
//!
//! ```text
//! (xi^2 - 1)^m  (1 - eta^2)^m  (1 + xi eta)^pA  (1 - xi eta)^pB
//! (xi + eta)^aA (xi - eta)^aB
//! ```
//!
//! The classical Fortran codes expand all six binomials inside one six-deep
//! nested loop, which is why those routines are unreadable and why transcription
//! errors in them survived for decades. Here each factor is built as its own
//! polynomial and the six are multiplied together. The cost is the same order,
//! the derivation is visible in the source, and each factor can be unit-tested
//! on its own.
//!
//! Once the product is formed, the integral is a single contraction against the
//! auxiliary tables:
//!
//! ```text
//! integral = sum_{i,j} coefficient(i, j) * A_i(alpha) * B_j(beta)
//! ```

/// Dense polynomial `sum_{i,j} c(i,j) xi^i eta^j`.
///
/// Stored row-major in `xi`: `coefficients[i * (eta_degree + 1) + j]`.
/// Degrees stay small (below about 40 for any realistic Slater basis), so a
/// dense representation is both simpler and faster than a sparse one.
#[derive(Debug, Clone, PartialEq)]
pub struct BivariatePolynomial {
    xi_degree: usize,
    eta_degree: usize,
    coefficients: Vec<f64>,
}

impl BivariatePolynomial {
    /// Zero polynomial with room for the stated degrees.
    pub fn zeros(xi_degree: usize, eta_degree: usize) -> Self {
        Self {
            xi_degree,
            eta_degree,
            coefficients: vec![0.0; (xi_degree + 1) * (eta_degree + 1)],
        }
    }

    /// The constant polynomial `1`, the identity for multiplication.
    pub fn one() -> Self {
        let mut polynomial = Self::zeros(0, 0);
        polynomial.coefficients[0] = 1.0;
        polynomial
    }

    /// Highest power of `xi` the storage allows.
    pub fn xi_degree(&self) -> usize {
        self.xi_degree
    }

    /// Highest power of `eta` the storage allows.
    pub fn eta_degree(&self) -> usize {
        self.eta_degree
    }

    /// Coefficient of `xi^i eta^j`, zero outside the stored degrees.
    #[inline]
    pub fn coefficient(&self, i: usize, j: usize) -> f64 {
        if i > self.xi_degree || j > self.eta_degree {
            return 0.0;
        }
        self.coefficients[i * (self.eta_degree + 1) + j]
    }

    /// Adds `value` to the coefficient of `xi^i eta^j`.
    #[inline]
    pub fn add_to(&mut self, i: usize, j: usize, value: f64) {
        let index = i * (self.eta_degree + 1) + j;
        self.coefficients[index] += value;
    }

    /// Ordinary polynomial product.
    pub fn multiply(&self, other: &Self) -> Self {
        let mut product = Self::zeros(
            self.xi_degree + other.xi_degree,
            self.eta_degree + other.eta_degree,
        );
        for i in 0..=self.xi_degree {
            for j in 0..=self.eta_degree {
                let left = self.coefficient(i, j);
                if left == 0.0 {
                    continue;
                }
                for k in 0..=other.xi_degree {
                    for l in 0..=other.eta_degree {
                        let right = other.coefficient(k, l);
                        if right == 0.0 {
                            continue;
                        }
                        product.add_to(i + k, j + l, left * right);
                    }
                }
            }
        }
        product
    }

    /// Multiplies every coefficient by `scale`, in place.
    pub fn scale(&mut self, scale: f64) {
        for coefficient in &mut self.coefficients {
            *coefficient *= scale;
        }
    }

    /// Adds `scale * other` into `self`.
    ///
    /// Panics if `other` does not fit; callers size the accumulator first.
    pub fn add_scaled(&mut self, other: &Self, scale: f64) {
        debug_assert!(other.xi_degree <= self.xi_degree);
        debug_assert!(other.eta_degree <= self.eta_degree);
        for i in 0..=other.xi_degree {
            for j in 0..=other.eta_degree {
                let value = other.coefficient(i, j);
                if value != 0.0 {
                    self.add_to(i, j, scale * value);
                }
            }
        }
    }

    /// Contracts with the auxiliary tables, shifting the table indices.
    ///
    /// ```text
    /// sum_{i,j} coefficient(i, j) * a[i + xi_shift] * b[j + eta_shift]
    /// ```
    ///
    /// The shifts exist for the radial derivative: differentiating `A_k(alpha)`
    /// gives `-A_(k+1)(alpha)` and likewise for `B`, so `dS/dR` is the same
    /// polynomial contracted against tables offset by one. Building the tables
    /// one order longer and shifting is exact, and it avoids rebuilding the
    /// integrand for the derivative.
    pub fn contract_shifted(&self, a: &[f64], b: &[f64], xi_shift: usize, eta_shift: usize) -> f64 {
        assert!(
            a.len() > self.xi_degree + xi_shift,
            "auxiliary A table too short for shift {xi_shift}: have {}, need {}",
            a.len(),
            self.xi_degree + xi_shift + 1
        );
        assert!(
            b.len() > self.eta_degree + eta_shift,
            "auxiliary B table too short for shift {eta_shift}: have {}, need {}",
            b.len(),
            self.eta_degree + eta_shift + 1
        );
        let mut total = 0.0;
        for i in 0..=self.xi_degree {
            for j in 0..=self.eta_degree {
                let coefficient = self.coefficient(i, j);
                if coefficient != 0.0 {
                    total += coefficient * a[i + xi_shift] * b[j + eta_shift];
                }
            }
        }
        total
    }

    /// Contracts the polynomial with the auxiliary tables.
    ///
    /// ```text
    /// sum_{i,j} coefficient(i, j) * a[i] * b[j]
    /// ```
    ///
    /// The caller must have built `a` and `b` to at least the polynomial's
    /// degrees; that is checked, because a short table would silently truncate
    /// the integral rather than fail.
    pub fn contract(&self, a: &[f64], b: &[f64]) -> f64 {
        assert!(
            a.len() > self.xi_degree,
            "auxiliary A table too short: have {}, need {}",
            a.len(),
            self.xi_degree + 1
        );
        assert!(
            b.len() > self.eta_degree,
            "auxiliary B table too short: have {}, need {}",
            b.len(),
            self.eta_degree + 1
        );
        let mut total = 0.0;
        for i in 0..=self.xi_degree {
            for j in 0..=self.eta_degree {
                let coefficient = self.coefficient(i, j);
                if coefficient != 0.0 {
                    total += coefficient * a[i] * b[j];
                }
            }
        }
        total
    }
}

/// `(xi + sign * eta)^power` expanded by the binomial theorem.
///
/// `sign` is `+1` for the centre-A radial factor `(xi + eta)` and `-1` for the
/// centre-B factor `(xi - eta)`.
pub fn shifted_sum_power(power: usize, sign: f64) -> BivariatePolynomial {
    let mut polynomial = BivariatePolynomial::zeros(power, power);
    for u in 0..=power {
        // term: C(power, u) * xi^(power - u) * (sign * eta)^u
        let coefficient = super::primitive::binomial(power as i32, u as i32) * sign.powi(u as i32);
        polynomial.add_to(power - u, u, coefficient);
    }
    polynomial
}

/// `(1 + sign * xi eta)^power` expanded by the binomial theorem.
///
/// `sign` is `+1` for `cos(theta_A) = (1 + xi eta)/(xi + eta)` and `-1` for the
/// lined-up `cos(theta_B) = (1 - xi eta)/(xi - eta)`.
pub fn cross_product_power(power: usize, sign: f64) -> BivariatePolynomial {
    let mut polynomial = BivariatePolynomial::zeros(power, power);
    for s in 0..=power {
        // term: C(power, s) * (sign * xi eta)^s
        let coefficient = super::primitive::binomial(power as i32, s as i32) * sign.powi(s as i32);
        polynomial.add_to(s, s, coefficient);
    }
    polynomial
}

/// `(xi^2 - 1)^m (1 - eta^2)^m`, the factor produced by `sin^m theta` on both
/// centres.
///
/// `sin(theta_A) sin(theta_B) = sqrt((xi^2 - 1)(1 - eta^2)) / ((xi + eta)(xi - eta))`
/// on each centre, and the two half-powers combine into this integer power. The
/// matching denominator is absorbed by reducing the `(xi +- eta)` exponents in
/// [`super::overlap`].
pub fn transverse_factor(m: usize) -> BivariatePolynomial {
    let mut xi_part = BivariatePolynomial::zeros(2 * m, 0);
    for i in 0..=m {
        // (xi^2 - 1)^m = sum_i C(m, i) xi^(2i) (-1)^(m - i)
        let sign = if (m - i) % 2 == 0 { 1.0 } else { -1.0 };
        xi_part.add_to(2 * i, 0, super::primitive::binomial(m as i32, i as i32) * sign);
    }
    let mut eta_part = BivariatePolynomial::zeros(0, 2 * m);
    for j in 0..=m {
        // (1 - eta^2)^m = sum_j C(m, j) (-1)^j eta^(2j)
        let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
        eta_part.add_to(0, 2 * j, super::primitive::binomial(m as i32, j as i32) * sign);
    }
    xi_part.multiply(&eta_part)
}
