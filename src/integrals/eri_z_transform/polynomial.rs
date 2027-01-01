//! Small real polynomials in x=t^2. No quadrature, FFT, or complex arithmetic.

pub(super) const CAPACITY: usize = 33;

#[derive(Clone, Copy, Debug)]
pub(super) struct Poly {
    pub degree: usize,
    pub coefficients: [f64; CAPACITY],
}

impl Default for Poly {
    fn default() -> Self {
        Self {
            degree: 0,
            coefficients: [0.0; CAPACITY],
        }
    }
}

impl Poly {
    pub fn constant(value: f64) -> Self {
        let mut result = Self::default();
        result.coefficients[0] = value;
        result
    }

    pub fn affine(value: [f64; 2]) -> Self {
        let mut result = Self::constant(value[0]);
        result.degree = 1;
        result.coefficients[1] = value[1];
        result
    }

    pub fn multiply(&self, other: &Self) -> Self {
        let degree = self.degree + other.degree;
        assert!(degree < CAPACITY);
        let mut result = Self {
            degree,
            ..Self::default()
        };
        for i in 0..=self.degree {
            for j in 0..=other.degree {
                result.coefficients[i + j] += self.coefficients[i] * other.coefficients[j];
            }
        }
        result
    }

    pub fn add_scaled(&mut self, other: &Self, scale: f64) {
        self.degree = self.degree.max(other.degree);
        for k in 0..=other.degree {
            self.coefficients[k] += scale * other.coefficients[k];
        }
    }

    pub fn boys_dot(&self, boys: &[f64]) -> f64 {
        self.coefficients[..=self.degree]
            .iter()
            .zip(boys)
            .map(|(a, b)| a * b)
            .sum()
    }
}

pub(super) fn factorials() -> [f64; CAPACITY] {
    let mut values = [1.0; CAPACITY];
    for k in 1..CAPACITY {
        values[k] = values[k - 1] * k as f64;
    }
    values
}

/// Explicit coefficient sum for the one-axis correlated Gaussian moment.
/// `power(factor, exponent)` selects direct or cached affine polynomial powers.
pub(super) fn moment(
    m: usize,
    n: usize,
    factorial: &[f64; CAPACITY],
    mut power: impl FnMut(usize, usize) -> Poly,
) -> Poly {
    let mut result = Poly::default();
    for i in 0..=m / 2 {
        for j in 0..=n / 2 {
            for k in 0..=(m - 2 * i).min(n - 2 * j) {
                let a = m - 2 * i - k;
                let c = n - 2 * j - k;
                let weight = factorial[m] * factorial[n]
                    / (factorial[a] * factorial[c] * factorial[i] * factorial[j] * factorial[k]);
                let term = power(0, a)
                    .multiply(&power(1, c))
                    .multiply(&power(2, i))
                    .multiply(&power(3, j))
                    .multiply(&power(4, k));
                result.add_scaled(&term, weight);
            }
        }
    }
    result
}

pub(super) fn direct_moment(
    m: usize,
    n: usize,
    factors: &[[f64; 2]; 5],
    factorial: &[f64; CAPACITY],
) -> Poly {
    moment(m, n, factorial, |factor, exponent| {
        let mut value = Poly::constant(1.0);
        let affine = Poly::affine(factors[factor]);
        for _ in 0..exponent {
            value = value.multiply(&affine);
        }
        value
    })
}

#[derive(Default)]
pub(super) struct AxisCache {
    powers: [Vec<Poly>; 5],
    univariate_a: Vec<Poly>,
    univariate_c: Vec<Poly>,
    pub moments: Vec<Poly>,
}

impl AxisCache {
    pub fn prepare(
        &mut self,
        mmax: usize,
        nmax: usize,
        factors: &[[f64; 2]; 5],
        factorial: &[f64; CAPACITY],
        factored: bool,
    ) {
        let limits = [mmax, nmax, mmax / 2, nmax / 2, mmax.min(nmax)];
        for factor in 0..5 {
            let powers = &mut self.powers[factor];
            powers.resize(limits[factor] + 1, Poly::default());
            powers[0] = Poly::constant(1.0);
            let affine = Poly::affine(factors[factor]);
            for exponent in 1..=limits[factor] {
                powers[exponent] = powers[exponent - 1].multiply(&affine);
            }
        }
        if factored {
            for (limit, mean, variance, output) in [
                (mmax, 0, 2, &mut self.univariate_a),
                (nmax, 1, 3, &mut self.univariate_c),
            ] {
                output.resize(limit + 1, Poly::default());
                for r in 0..=limit {
                    let mut value = Poly::default();
                    for i in 0..=r / 2 {
                        let term = self.powers[mean][r - 2 * i].multiply(&self.powers[variance][i]);
                        value.add_scaled(
                            &term,
                            factorial[r] / (factorial[r - 2 * i] * factorial[i]),
                        );
                    }
                    output[r] = value;
                }
            }
        }
        self.moments
            .resize((mmax + 1) * (nmax + 1), Poly::default());
        for m in 0..=mmax {
            for n in 0..=nmax {
                self.moments[m * (nmax + 1) + n] = if factored {
                    let mut value = Poly::default();
                    for k in 0..=m.min(n) {
                        let term = self.univariate_a[m - k]
                            .multiply(&self.univariate_c[n - k])
                            .multiply(&self.powers[4][k]);
                        let weight = factorial[m] * factorial[n]
                            / (factorial[k] * factorial[m - k] * factorial[n - k]);
                        value.add_scaled(&term, weight);
                    }
                    value
                } else {
                    moment(m, n, factorial, |factor, exponent| {
                        self.powers[factor][exponent]
                    })
                };
            }
        }
    }
}
