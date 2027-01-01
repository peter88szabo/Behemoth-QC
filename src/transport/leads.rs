//! Reservoir embeddings in K(z)=zS-H convention.
//!
//! Implements the wide-band projectors and Lopez-Sancho doubling described in
//! the supplied Behemoth notes (26 November 2026), sections 3–5; see also
//! Pauly et al., New J. Phys. 10, 125019 (2008), Appendix C.

use super::algebra::{
    adjoint, finite, hermitian, inverse, metric_power, norm, solve_panel, width_factor, Complex,
    Matrix,
};
use anyhow::{bail, ensure, Result};
use ndarray::{s, Axis};

/// A retarded embedding on the complete device AO dimension. All energies,
/// shifts and widths use hartree. Implementations must provide analytic values
/// throughout Im(z)>0 for density poles, not interpolate a real-axis width table.
pub trait Lead {
    /// Full device dimension on which the embedding acts.
    fn dimension(&self) -> usize;
    /// Retarded self-energy, with the same complex energy at both vertices.
    fn retarded(&self, z: Complex) -> Result<Matrix>;
    /// Coefficient L in Sigma(z) ~ z L + O(1), from exterior overlap.
    /// The projected spectral sum is M=(S_CC-sum L)^-1, not generally S_CC^-1.
    fn overlap_correction(&self) -> Result<Matrix>;
    /// Optional factor of an exactly energy-independent broadening. Returning
    /// (W,minimum) promises Gamma=W W† after clipping only negative roundoff;
    /// minimum is the original smallest eigenvalue, so every solve must still
    /// apply its own passivity tolerance. Energy-dependent leads return None.
    fn constant_width_factor(&self) -> Option<(&Matrix, f64)> {
        None
    }
}

/// Constant self-energy Lambda - i Gamma/2 in native AO coordinates.
#[derive(Clone, Debug)]
pub struct WideBandLead {
    sigma: Matrix,
    factor: Matrix,
    minimum_width: f64,
}

impl WideBandLead {
    /// Build a physical, energy-independent contact from covariant AO shift
    /// and full-width matrices. Both matrices must already use the device basis.
    pub fn new(shift: Matrix, width: Matrix) -> Result<Self> {
        hermitian(&shift, "contact shift")?;
        hermitian(&width, "contact width")?;
        ensure!(
            shift.dim() == width.dim(),
            "contact shift/width dimensions differ"
        );
        width_factor(&width, 1e-13)?;
        let sigma = shift + width.mapv(|v| Complex::new(0.0, -0.5) * v);
        // Cache the width derived from the actual stored self-energy, including
        // any accepted Hermiticity roundoff in Lambda. Do not enforce the
        // caller's tolerance here: assemble checks the cached minimum on EVERY
        // solve. No small positive tunnelling channel is removed.
        let gamma = (&sigma - adjoint(&sigma)).mapv(|v| Complex::new(0.0, 1.0) * v);
        let (factor, minimum_width) = width_factor(&gamma, f64::MAX)?;
        Ok(Self {
            sigma,
            factor,
            minimum_width,
        })
    }

    /// Equal-width contact spanning a native AO subset Q. The orthonormal
    /// channels are U=S^(1/2)Q(Q†SQ)^(-1/2); hence the AO projector is
    /// S Q(Q†SQ)^(-1)Q† S. This preserves the physical subspace in a
    /// nonorthogonal basis. It is not a diagonal imaginary AO potential.
    /// Indices are zero based, unique, and must include all intended radial
    /// contractions. `width` is a full width and `shift` a real shift, in hartree.
    pub fn on_aos(overlap: &Matrix, indices: &[usize], width: f64, shift: f64) -> Result<Self> {
        metric_power(overlap, 0.0, 0.0)?;
        ensure!(!indices.is_empty(), "contact AO subset is empty");
        ensure!(
            width.is_finite() && width >= 0.0 && shift.is_finite(),
            "invalid contact width or shift"
        );
        let mut unique = std::collections::HashSet::new();
        for &i in indices {
            ensure!(
                i < overlap.nrows() && unique.insert(i),
                "duplicate or out-of-range contact AO {i}"
            );
        }
        let sq = overlap.select(Axis(1), indices);
        let sub = overlap.select(Axis(0), indices).select(Axis(1), indices);
        let projector = sq.dot(&solve_panel(&sub, &adjoint(&sq))?);
        Self::new(projector.mapv(|v| v * shift), projector.mapv(|v| v * width))
    }
}

impl Lead for WideBandLead {
    fn constant_width_factor(&self) -> Option<(&Matrix, f64)> {
        Some((&self.factor, self.minimum_width))
    }
    fn dimension(&self) -> usize {
        self.sigma.nrows()
    }
    fn retarded(&self, z: Complex) -> Result<Matrix> {
        ensure!(
            z.re.is_finite() && z.im.is_finite() && z.im >= 0.0,
            "retarded energy must lie in the closed upper half-plane"
        );
        Ok(self.sigma.clone())
    }
    fn overlap_correction(&self) -> Result<Matrix> {
        Ok(Matrix::zeros(self.sigma.dim()))
    }
}

/// Tolerances for surface doubling. `energy_scale` has the units of the input
/// pencil (hartree for a Hamiltonian solve, dimensionless for overlap-only).
#[derive(Clone, Copy, Debug)]
pub struct SurfaceOptions {
    pub tolerance: f64,
    pub residual_tolerance: f64,
    pub energy_scale: f64,
    pub max_iterations: usize,
}
impl Default for SurfaceOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-13,
            residual_tolerance: 1e-7,
            energy_scale: 1.0,
            max_iterations: 200,
        }
    }
}

/// Surface block with an independently evaluated original fixed-point residual.
#[derive(Debug)]
pub struct SurfaceResult {
    pub green: Matrix,
    pub iterations: usize,
    pub residual: f64,
}

/// Decimate a semi-infinite sequence numbered away from the device. D=K00,
/// B=K01 and C=K10 must all use the same z; C is generally NOT B† at complex
/// energy. Every update uses old blocks, with one LU factorization per iteration.
/// Both effective hoppings must decay and the original Dyson equation must
/// pass its residual test. Failure returns an error, never a partial surface.
pub fn surface_green(
    d: &Matrix,
    b: &Matrix,
    c: &Matrix,
    options: SurfaceOptions,
) -> Result<SurfaceResult> {
    for (a, name) in [
        (d, "surface diagonal"),
        (b, "surface forward"),
        (c, "surface backward"),
    ] {
        finite(a, name)?;
    }
    ensure!(
        d.nrows() == d.ncols() && b.dim() == d.dim() && c.dim() == d.dim(),
        "incompatible principal-layer dimensions"
    );
    ensure!(
        options.tolerance.is_finite()
            && options.tolerance > 0.0
            && options.residual_tolerance.is_finite()
            && options.residual_tolerance > 0.0
            && options.energy_scale.is_finite()
            && options.energy_scale > 0.0
            && options.max_iterations > 0,
        "invalid surface convergence settings"
    );
    let n = d.nrows();
    let (mut ds, mut db, mut upper, mut lower) = (d.clone(), d.clone(), b.clone(), c.clone());
    for step in 1..=options.max_iterations {
        let mut rhs = Matrix::zeros((n, 2 * n));
        rhs.slice_mut(s![.., ..n]).assign(&lower);
        rhs.slice_mut(s![.., n..]).assign(&upper);
        let xy = solve_panel(&db, &rhs)?;
        let x = xy.slice(s![.., ..n]);
        let y = xy.slice(s![.., n..]);
        let bx = upper.dot(&x);
        let cy = lower.dot(&y);
        ds -= &bx;
        db = db - &bx - &cy;
        let next_upper = -upper.dot(&y);
        let next_lower = -lower.dot(&x);
        upper = next_upper;
        lower = next_lower;
        finite(&db, "decimated bulk pencil")?;
        if norm(&upper).max(norm(&lower)) <= options.tolerance * norm(&db).max(options.energy_scale)
        {
            let green = inverse(&ds)?;
            let residual = norm(&((d - b.dot(&green).dot(c)).dot(&green) - Matrix::eye(n)))
                / (n as f64).sqrt();
            ensure!(residual.is_finite() && residual<=options.residual_tolerance, "surface fixed-point residual {residual:.3e} exceeds {:.3e}; check eta and conditioning",options.residual_tolerance);
            return Ok(SurfaceResult {
                green,
                iterations: step,
                residual,
            });
        }
    }
    bail!(
        "surface doubling failed after {} iterations",
        options.max_iterations
    )
}

/// Native AO coupling of a device to a homogeneous, nearest-layer electrode.
/// Orientation is set by H01/S01 towards its own bulk. For the other end swap
/// forward blocks with their adjoints before constructing this lead.
#[derive(Clone, Debug)]
pub struct LayeredLead {
    h00: Matrix,
    s00: Matrix,
    h01: Matrix,
    s01: Matrix,
    hc: Matrix,
    sc: Matrix,
    shift: f64,
    options: SurfaceOptions,
}

impl LayeredLead {
    /// Hc/Sc have device rows and surface-layer columns. A rigid lead shift U
    /// acts on both its bulk and its bulk-like interface, so all pencils below
    /// use z-U. For a nonrigid interface, construct the actual biased blocks
    /// with U=0. The principal layer must include all significant H02/S02.
    pub fn new(
        h00: Matrix,
        s00: Matrix,
        h01: Matrix,
        s01: Matrix,
        hc: Matrix,
        sc: Matrix,
        shift: f64,
        options: SurfaceOptions,
    ) -> Result<Self> {
        hermitian(&h00, "lead H00")?;
        metric_power(&s00, 0.0, 0.0)?;
        ensure!(
            h00.dim() == s00.dim() && h00.dim() == h01.dim() && h00.dim() == s01.dim(),
            "lead block dimensions differ"
        );
        for (a, name) in [
            (&h01, "lead H01"),
            (&s01, "lead S01"),
            (&hc, "interface H"),
            (&sc, "interface S"),
        ] {
            finite(a, name)?;
        }
        ensure!(
            hc.dim() == sc.dim() && hc.ncols() == h00.nrows() && shift.is_finite(),
            "invalid interface or lead shift"
        );
        // A sufficient bound is too restrictive for diffuse Gaussian bases.
        // Check the actual Bloch metric on a mesh; callers must additionally
        // converge the principal-layer range and transverse/longitudinal mesh.
        for k in 0..64 {
            let phase = Complex::from_polar(1.0, 2.0 * std::f64::consts::PI * k as f64 / 64.0);
            let sk = &s00 + &s01.mapv(|v| phase * v) + adjoint(&s01).mapv(|v| phase.conj() * v);
            metric_power(&sk, 0.0, 0.0)?;
        }
        Ok(Self {
            h00,
            s00,
            h01,
            s01,
            hc,
            sc,
            shift,
            options,
        })
    }

    /// Surface Green function and diagnostics at the rigidly shifted energy.
    pub fn surface(&self, z: Complex) -> Result<SurfaceResult> {
        ensure!(
            z.re.is_finite() && z.im.is_finite() && z.im > 0.0,
            "layered leads require Im(z)>0; converge this numerical eta"
        );
        let q = z - self.shift;
        surface_green(
            &(self.s00.mapv(|v| q * v) - &self.h00),
            &(self.s01.mapv(|v| q * v) - &self.h01),
            &(adjoint(&self.s01).mapv(|v| q * v) - adjoint(&self.h01)),
            self.options,
        )
    }
}

impl Lead for LayeredLead {
    fn dimension(&self) -> usize {
        self.hc.nrows()
    }
    fn retarded(&self, z: Complex) -> Result<Matrix> {
        let g = self.surface(z)?.green;
        embedding(z - self.shift, &self.hc, &self.sc, &g)
    }
    fn overlap_correction(&self) -> Result<Matrix> {
        let gs = surface_green(&self.s00, &self.s01, &adjoint(&self.s01), self.options)?.green;
        Ok(self.sc.dot(&gs).dot(&adjoint(&self.sc)))
    }
}

/// Schur self-energy (z Sc-Hc) g (z Sc†-Hc†), in hartree. The right-hand
/// vertex is formed from H/S separately; conjugating the already formed left
/// vertex would incorrectly replace z by z* on an imaginary-energy contour.
pub fn embedding(z: Complex, hc: &Matrix, sc: &Matrix, g: &Matrix) -> Result<Matrix> {
    finite(hc, "interface Hamiltonian")?;
    finite(sc, "interface overlap")?;
    finite(g, "surface Green function")?;
    ensure!(
        z.re.is_finite() && z.im.is_finite() && z.im >= 0.0,
        "invalid retarded energy"
    );
    ensure!(
        hc.dim() == sc.dim() && g.nrows() == g.ncols() && hc.ncols() == g.nrows(),
        "embedding dimensions differ"
    );
    Ok((sc.mapv(|v| z * v) - hc)
        .dot(g)
        .dot(&(adjoint(sc).mapv(|v| z * v) - adjoint(hc))))
}

/// Environment of a pristine finite patch: Sigma=z Spp-Hpp-(g0pp)^-1.
/// g0pp must be projected AFTER reciprocal-space inversion and integration;
/// using an intact-sheet on-site Green function as an exterior duplicates the
/// patch. The returned covariant block can be mapped to device indices below.
pub fn patch_embedding(z: Complex, h: &Matrix, s: &Matrix, g: &Matrix) -> Result<Matrix> {
    hermitian(h, "pristine patch Hamiltonian")?;
    hermitian(s, "pristine patch overlap")?;
    ensure!(
        h.dim() == s.dim() && h.dim() == g.dim(),
        "patch dimensions differ"
    );
    ensure!(
        z.re.is_finite() && z.im.is_finite() && z.im > 0.0,
        "invalid patch complex energy"
    );
    Ok(s.mapv(|v| z * v) - h - inverse(g)?)
}

/// Insert a patch/contact block in an otherwise zero device matrix. Index
/// order is the supplied patch order; duplicate indices would double count.
pub fn map_block(block: &Matrix, indices: &[usize], dimension: usize) -> Result<Matrix> {
    finite(block, "mapped block")?;
    ensure!(
        block.dim() == (indices.len(), indices.len()) && dimension > 0,
        "invalid mapped block shape"
    );
    let mut seen = std::collections::HashSet::new();
    for &i in indices {
        ensure!(i < dimension && seen.insert(i), "invalid mapped index {i}");
    }
    let mut out = Matrix::zeros((dimension, dimension));
    for (i, &a) in indices.iter().enumerate() {
        for (j, &b) in indices.iter().enumerate() {
            out[(a, b)] = block[(i, j)];
        }
    }
    Ok(out)
}

/// On-site propagator of the orthogonal, infinite graphene pi model, per spin.
/// Midpoint fractional reciprocal coordinates match validate_transport.py.
/// This describes one site of an intact sheet, not a flake's exterior. Hopping,
/// Dirac energy and z are hartree; finite eta and nk must be converged together.
pub fn graphene_onsite(z: Complex, hopping: f64, dirac: f64, nk: usize) -> Result<Complex> {
    ensure!(
        z.re.is_finite()
            && z.im.is_finite()
            && z.im > 0.0
            && hopping.is_finite()
            && dirac.is_finite()
            && nk > 0,
        "invalid graphene grid or energy"
    );
    let phases: Vec<_> = (0..nk)
        .map(|k| {
            Complex::from_polar(
                1.0,
                2.0 * std::f64::consts::PI * (k as f64 + 0.5) / nk as f64,
            )
        })
        .collect();
    let q = z - dirac;
    let mut sum = Complex::new(0.0, 0.0);
    for &a in &phases {
        for &b in &phases {
            let f = Complex::new(1.0, 0.0) + a + b;
            sum += q / (q * q - hopping * hopping * f.norm_sqr());
        }
    }
    Ok(sum / (nk as f64).powi(2))
}
