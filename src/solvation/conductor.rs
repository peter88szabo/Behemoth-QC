//! The conductor-like screening equations.
//!
//! On a conductor the total potential vanishes at the surface, which fixes the
//! surface charges `q` from the solute potential `V` at the tesserae:
//!
//! ```text
//! S q = -f(eps) V
//! S_ii = 1.0694 sqrt(4 pi / a_i),    S_ij = 1 / |r_i - r_j|
//! f(eps) = (eps - 1) / (eps + x)
//! ```
//!
//! The diagonal is the self-interaction of a uniformly charged disc of area
//! `a_i` (Klamt 1993 eq. 7b gives 3.8/sqrt(a); the 1.0694 sqrt(4 pi) = 3.79
//! form is how Cossi et al. write the same thing). `x` is COSMO's 0.5 or
//! C-PCM's 0; with 0 the total surface charge obeys Gauss's law exactly,
//! `sum q = -(eps-1)/eps Q_solute`.
//!
//! # Why the off-diagonal is not simply 1/r
//!
//! On a union of overlapping spheres, two tesserae belonging to different
//! spheres can lie arbitrarily close to one another near an intersection
//! circle. A bare `1/r` then exceeds the diagonal, `S` stops being positive
//! definite, and the solve fails outright -- which it does, for instance, on
//! methanol.
//!
//! The fix is the one York and Karplus introduced (*J. Phys. Chem. A* **103**,
//! 11060 (1999)) and that ORCA calls its Gaussian charge scheme: each tessera
//! carries a normalised spherical Gaussian rather than a point, so
//!
//! ```text
//! S_ij = erf(zeta_ij r_ij) / r_ij,   zeta_ij = zeta_i zeta_j / sqrt(zeta_i^2 + zeta_j^2)
//! ```
//!
//! which tends to `2 zeta_ij / sqrt(pi)` as `r -> 0` instead of diverging, and
//! is indistinguishable from `1/r` once the tesserae are more than a couple of
//! widths apart. The exponent is fixed by requiring the Gaussian's own
//! self-energy `zeta_i sqrt(2/pi)` to equal the disc value above, giving
//! `zeta_i = (1.0694 pi sqrt(2)) / sqrt(a_i)`. The diagonal is unchanged.
//!
//! The Gaussian Coulomb matrix is a Gram matrix. At a sphere intersection,
//! two nearly coincident surface elements can make the smallest eigenvalue
//! much smaller than the self-energy. Rounding the exponent independently
//! can then change the sign of that eigenvalue. Use the same self-energy
//! constant and the finite Boys integral down to the contact limit.
//!
//! The screening free energy is `G_pol = 1/2 V . q`, negative definite: half
//! the interaction, because the other half is the work of polarising the
//! dielectric.

use anyhow::{ensure, Context, Result};
use ndarray::{Array1, Array2};

use super::cavity::Cavity;

/// Gaussian exponent times the square root of the tessera area, dimensionless.
/// At equal widths and zero separation the pair interaction must equal
/// S_ii = zeta_i sqrt(2/pi). Keep the algebraic identity at full precision.
pub const GAUSSIAN_EXPONENT_SCALE: f64 =
    SELF_ENERGY_SCALE * std::f64::consts::PI * std::f64::consts::SQRT_2;

/// The constant in the disc self-energy `S_ii = 1.0694 sqrt(4 pi / a_i)`.
pub const SELF_ENERGY_SCALE: f64 = 1.0694;

/// How the surface elements interact with one another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SurfaceElements {
    /// Point charges, `S_ij = 1 / r_ij`. Faithful to the original papers but
    /// singular when two tesserae nearly coincide.
    Point,
    /// Spherical Gaussians, `S_ij = erf(zeta_ij r_ij) / r_ij`. Regular
    /// everywhere and the default.
    Gaussian,
}

/// Which dielectric scaling to apply to the conductor solution.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Scaling {
    /// `f = (eps - 1) / (eps + 0.5)`, the original COSMO choice.
    Cosmo,
    /// `f = (eps - 1) / eps`, which makes the surface charge obey Gauss's law.
    CPcm,
}

impl Scaling {
    pub fn factor(self, epsilon: f64) -> f64 {
        match self {
            Self::Cosmo => (epsilon - 1.0) / (epsilon + 0.5),
            Self::CPcm => (epsilon - 1.0) / epsilon,
        }
    }
}

/// The factorised conductor matrix for one cavity.
pub struct ConductorSolver {
    /// Lower Cholesky factor of `S`.
    cholesky: Array2<f64>,
    scale: f64,
}

impl ConductorSolver {
    /// Builds the solver with Gaussian surface elements.
    pub fn new(cavity: &Cavity, epsilon: f64, scaling: Scaling) -> Result<Self> {
        Self::with_elements(cavity, epsilon, scaling, SurfaceElements::Gaussian)
    }

    /// Build and factor the electrostatic surface interaction in inverse bohr.
    /// Areas in bohr² include burial switching. For Gaussian elements the
    /// normalized pair integral is erf(z r)/r = 2 z F_0((z r)²)/sqrt(pi).
    /// This form remains accurate when centers on different spheres nearly
    /// coincide. Exact duplicates still give an ill-defined charge solve.
    pub fn with_elements(
        cavity: &Cavity,
        epsilon: f64,
        scaling: Scaling,
        elements: SurfaceElements,
    ) -> Result<Self> {
        ensure!(epsilon >= 1.0, "a dielectric constant below one is unphysical, got {epsilon}");
        let n = cavity.len();
        let zeta: Vec<f64> = cavity
            .tesserae
            .iter()
            .map(|t| GAUSSIAN_EXPONENT_SCALE / t.area.sqrt())
            .collect();
        let mut s = Array2::<f64>::zeros((n, n));
        for i in 0..n {
            let t = &cavity.tesserae[i];
            s[(i, i)] = SELF_ENERGY_SCALE * (4.0 * std::f64::consts::PI / t.area).sqrt();
            for j in 0..i {
                let u = &cavity.tesserae[j];
                let d = [
                    t.position[0] - u.position[0],
                    t.position[1] - u.position[1],
                    t.position[2] - u.position[2],
                ];
                let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                ensure!(r > 1e-10, "tesserae {i} and {j} coincide");
                let value = match elements {
                    SurfaceElements::Point => 1.0 / r,
                    SurfaceElements::Gaussian => {
                        let z = zeta[i] * zeta[j] / (zeta[i] * zeta[i] + zeta[j] * zeta[j]).sqrt();
                        std::f64::consts::FRAC_2_SQRT_PI * z
                            * crate::numeric::boys::boys_f0((z * r).powi(2))
                    }
                };
                s[(i, j)] = value;
                s[(j, i)] = value;
            }
        }
        let cholesky = cholesky_lower(&s).context("the conductor matrix is not positive definite")?;
        Ok(Self { cholesky, scale: scaling.factor(epsilon) })
    }

    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Surface charges for the solute potential `v` at the tesserae.
    pub fn charges(&self, v: &[f64]) -> Result<Vec<f64>> {
        ensure!(v.len() == self.cholesky.nrows(), "potential length does not match the cavity");
        let rhs: Array1<f64> = v.iter().map(|x| -self.scale * x).collect();
        Ok(cholesky_solve(&self.cholesky, &rhs).to_vec())
    }

    /// Recover the applied solute potential in Eh/e from its screening
    /// charges (e). The conductor satisfies S q = −f V, with S = L Lᵀ.
    /// Two products with L avoid constructing or inverting a second
    /// surface matrix. At f = 0 the charges contain no potential data.
    pub(super) fn applied_potential(&self, charges: &[f64]) -> Result<Vec<f64>> {
        ensure!(
            charges.len() == self.cholesky.nrows() && self.scale > 0.0,
            "a continuum gradient requires one charge per tessera and epsilon above one"
        );
        let q = ndarray::ArrayView1::from(charges);
        let intermediate = self.cholesky.t().dot(&q);
        Ok(self
            .cholesky
            .dot(&intermediate)
            .iter()
            .map(|x| -x / self.scale)
            .collect())
    }

    /// `1/2 V . q`, the screening free energy.
    pub fn energy(v: &[f64], q: &[f64]) -> f64 {
        0.5 * v.iter().zip(q).map(|(a, b)| a * b).sum::<f64>()
    }
}

fn cholesky_lower(a: &Array2<f64>) -> Result<Array2<f64>> {
    let n = a.nrows();
    let mut l = Array2::<f64>::zeros((n, n));
    for j in 0..n {
        let mut d = a[(j, j)];
        for k in 0..j {
            d -= l[(j, k)] * l[(j, k)];
        }
        ensure!(d > 0.0, "pivot {j} is {d}");
        let djj = d.sqrt();
        l[(j, j)] = djj;
        for i in (j + 1)..n {
            let mut s = a[(i, j)];
            for k in 0..j {
                s -= l[(i, k)] * l[(j, k)];
            }
            l[(i, j)] = s / djj;
        }
    }
    Ok(l)
}

fn cholesky_solve(l: &Array2<f64>, b: &Array1<f64>) -> Array1<f64> {
    let n = l.nrows();
    let mut y = Array1::<f64>::zeros(n);
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[(i, k)] * y[k];
        }
        y[i] = s / l[(i, i)];
    }
    let mut x = Array1::<f64>::zeros(n);
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[(k, i)] * x[k];
        }
        x[i] = s / l[(i, i)];
    }
    x
}
