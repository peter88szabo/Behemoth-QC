//! LibXC energy density, first derivatives and kernel on a block of points.
//!
//! The molecular code differentiates z=(ρ, ∇ρ, τ) for each spin. LibXC
//! differentiates y=(ρa,ρb,σaa,σab,σbb,τa,τb), where σst=∇ρs·∇ρt.
//! Transform the *second* derivative as Jᵀ f J + Σ vᵢ ∂²yᵢ/∂z².
//! The last term survives even for a functional linear in σ. Restricted
//! quantities use derivatives with respect to the total density, total
//! gradient and total positive kinetic density τ=Σ nᵢ|∇φᵢ|²/2.

mod response;
mod spin_response;
mod weighted;
use super::super::functionals::*;
use crate::integrals::range_separated::CoulombKernel;
use anyhow::{ensure, Result};
pub(crate) use response::ResponseXc;
pub(super) use weighted::Change;
pub(crate) use weighted::WeightedGga;

/// Maximum ten variables (two spins, each with ρ, three gradients and τ).
pub(super) type Descriptor = [f64; 10];

/// Two Cartesian curvatures in the order (k[P]+l[Q,Q]/2, k[Q]).
/// Their storage is smaller than one spin-general double-hybrid Change.
pub(super) type SingletChange<const N: usize = 4> = [[[f64; N]; N]; 2];

/// Derivatives of the local energy *per volume*, in atomic units. For
/// LDA and GGA only the leading 1 or 4 entries per spin are stored.
#[derive(Clone, Default)]
pub(super) struct Local {
    pub energy: f64,
    pub v: Descriptor,
    pub f: [Descriptor; 10],
}

/// LibXC coordinates. In RKS we use entries 0, 2 and 5 for total ρ, σ and τ.
#[derive(Default)]
struct Raw {
    energy: f64,
    v: [f64; 7],
    f: [[f64; 7]; 7],
}

impl Raw {
    /// Insert both entries of a symmetric block, including diagonal cases.
    fn set(&mut self, i: usize, j: usize, value: f64) {
        self.f[i][j] = value;
        self.f[j][i] = value;
    }

    /// The Jacobian of σ has at most two nonzeros per Cartesian gradient
    /// component. Accumulate in that sparse order to avoid a 7×10 matrix
    /// multiplication for every point. For σab there is just one mixed
    /// derivative in each triangle. No extra factor of two belongs there.
    fn cartesian(&self, z: &Descriptor, stride: usize, spins: usize) -> Local {
        let n = stride * spins;
        let mut result = Local {
            energy: self.energy,
            ..Default::default()
        };
        let mut j = [[(0usize, 0.); 2]; 10];
        for s in 0..spins {
            let at = s * stride;
            j[at][0] = (s, 1.);
            if stride == 5 {
                j[at + 4][0] = (5 + s, 1.);
            }
            if stride > 1 {
                for d in 1..4 {
                    let i = at + d;
                    j[i][0] = (2 + 2 * s, 2. * z[i]);
                    result.f[i][i] = 2. * self.v[2 + 2 * s];
                    if spins == 2 {
                        let other = (1 - s) * stride + d;
                        j[i][1] = (3, z[other]);
                        result.f[i][other] = self.v[3];
                    }
                }
            }
        }
        for i in 0..n {
            for &(a, x) in &j[i] {
                if x == 0. {
                    continue;
                }
                result.v[i] += self.v[a] * x;
                for l in 0..=i {
                    for &(b, y) in &j[l] {
                        if y != 0. {
                            result.f[i][l] += x * self.f[a][b] * y;
                        }
                    }
                }
            }
            for l in 0..i {
                result.f[l][i] = result.f[i][l];
            }
        }
        result
    }
}

/// A parsed, immutable semilocal functional. Exact exchange contributes
/// through the ERI response separately and must not be added here.
pub(super) enum Functional {
    Lda(LibxcAssembledLda),
    Gga(LibxcAssembledGga),
    HybridGga(LibxcHybridGga),
    Pbeh3c(Pbeh3cGga),
    Mgga(LibxcAssembledMgga),
    HybridMgga(LibxcHybridMgga),
    HybridPair(LibxcMggaPair),
}

impl Functional {
    /// This composite uses a custom combination of *reparametrized*
    /// exchange and correlation, each with its own LibXC kernel.
    pub fn is_pbeh_3c(spec: &str) -> bool {
        matches!(
            spec.trim().to_ascii_lowercase().as_str(),
            "pbeh-3c" | "pbeh3c"
        )
    }

    /// Use the same assembly and range-separation conventions as the SCF
    /// driver. Return the global exchange fraction or the operator for a
    /// range-separated hybrid. The two forms are mutually exclusive.
    pub fn parse(spec: &str) -> Result<(Self, f64, Option<CoulombKernel>)> {
        use LibxcSemilocalFamily::*;
        let f = if Self::is_pbeh_3c(spec) {
            Self::Pbeh3c(Pbeh3cGga::new()?)
        } else {
            match libxc_semilocal_family(spec)? {
                Lda => Self::Lda(LibxcAssembledLda::parse(spec)?),
                Gga => Self::Gga(LibxcAssembledGga::parse(spec)?),
                HybridGga => Self::HybridGga(LibxcHybridGga::new_for_scf(spec)?),
                Mgga => Self::Mgga(LibxcAssembledMgga::parse(spec)?),
                HybridMgga => match LibxcAssembledHybridMgga::parse_for_scf(spec)? {
                    LibxcAssembledHybridMgga::Single(x) => Self::HybridMgga(x),
                    LibxcAssembledHybridMgga::Pair(x) => Self::HybridPair(x),
                },
            }
        };
        // LDA and GGA batch evaluators check the flags of *both*
        // components before an empty input returns. This checks fxc
        // capability before selecting CPKS, without a trial density.
        let supported = match &f {
            Self::Lda(x) => x.evaluate_kernel_batch(&[], &[], &mut []).is_ok(),
            Self::Gga(x) => x
                .evaluate_spin_kernel_batch(&[], &[], &[], &[], &[], &mut [])
                .is_ok(),
            Self::Pbeh3c(x) => x
                .evaluate_spin_kernel_batch(&[], &[], &[], &[], &[], &mut [])
                .is_ok(),
            Self::HybridGga(x) => x
                .evaluate_spin_kernel_batch(&[], &[], &[], &[], &[], &mut [])
                .is_ok(),
            Self::Mgga(x) => x.supports_kernel(),
            Self::HybridMgga(x) => x.supports_kernel(),
            Self::HybridPair(x) => x.supports_kernel(),
        };
        ensure!(
            supported,
            "LibXC does not provide analytical second derivatives for {spec}"
        );
        let (fraction, range) = match &f {
            Self::Pbeh3c(_) => (Pbeh3cGga::EXACT_EXCHANGE_FRACTION, None),
            Self::HybridGga(x) => (x.exact_exchange_fraction(), x.range_separation()),
            Self::HybridMgga(x) => (x.exact_exchange_fraction(), x.range_separation()),
            Self::HybridPair(x) => (x.exact_exchange_fraction(), x.range_separation()),
            _ => (0., None),
        };
        Ok((f, fraction, range))
    }

    /// Number of scalar descriptors per independent spin at each point.
    pub fn stride(&self) -> usize {
        match self {
            Self::Lda(_) => 1,
            Self::Gga(_) | Self::HybridGga(_) | Self::Pbeh3c(_) => 4,
            _ => 5,
        }
    }

    /// Pack each input array contiguously for the existing LibXC batch
    /// interface. The full kernel is evaluated even at a point of zero
    /// quadrature weight, since derivatives of its weight can contribute.
    pub fn evaluate(&self, z: &[Descriptor], spins: usize) -> Result<Vec<Local>> {
        let stride = self.stride();
        let mut y: [Vec<f64>; 7] = std::array::from_fn(|_| vec![0.; z.len()]);
        for (i, p) in z.iter().enumerate() {
            for s in 0..spins {
                let offset = s * stride;
                y[s][i] = p[offset];
                if stride == 5 {
                    y[5 + s][i] = p[offset + 4];
                }
                if stride > 1 {
                    for t in s..spins {
                        y[2 + s + t][i] = (1..4).map(|d| p[offset + d] * p[t * stride + d]).sum();
                    }
                }
            }
        }
        let mut raw: Vec<Raw> = (0..z.len()).map(|_| Raw::default()).collect();
        let restricted = spins == 1;
        match self {
            Self::Lda(x) => lda(x, &y, restricted, &mut raw)?,
            Self::Gga(x) => gga(x, &y, restricted, &mut raw)?,
            Self::HybridGga(x) => gga(x, &y, restricted, &mut raw)?,
            Self::Pbeh3c(x) => gga(x, &y, restricted, &mut raw)?,
            Self::Mgga(x) => mgga(x, &y, restricted, &mut raw)?,
            Self::HybridMgga(x) => mgga(x, &y, restricted, &mut raw)?,
            Self::HybridPair(x) => mgga(x, &y, restricted, &mut raw)?,
        }
        raw.iter()
            .zip(z)
            .map(|(r, p)| {
                let value = r.cartesian(p, stride, spins);
                ensure!(
                    value.energy.is_finite()
                        && value
                            .v
                            .iter()
                            .chain(value.f.iter().flatten())
                            .all(|x| x.is_finite()),
                    "non-finite LibXC energy, potential or kernel in the analytic KS Hessian"
                );
                Ok(value)
            })
            .collect()
    }
}

/// Assemble ∂²e/∂ρs∂ρt. The closed-shell API already includes the
/// factors 1/2 for the spin densities in each derivative.
fn lda(
    x: &impl LdaKernelFunctional,
    y: &[Vec<f64>; 7],
    restricted: bool,
    r: &mut [Raw],
) -> Result<()> {
    let n = r.len();
    let mut v = vec![LdaOutput::default(); n];
    if restricted {
        let mut f = vec![0.; n];
        x.evaluate_restricted_batch(&y[0], &mut v);
        x.evaluate_restricted_kernel_batch(&y[0], &mut f)?;
        for ((p, v), f) in r.iter_mut().zip(v).zip(f) {
            p.energy = v.energy_density;
            p.v[0] = v.restricted_potential();
            p.set(0, 0, f);
        }
    } else {
        let mut f = vec![LdaKernelOutput::default(); n];
        x.evaluate_batch(&y[0], &y[1], &mut v);
        x.evaluate_kernel_batch(&y[0], &y[1], &mut f)?;
        for ((p, v), f) in r.iter_mut().zip(v).zip(f) {
            p.energy = v.energy_density;
            p.v[0] = v.potential_alpha;
            p.v[1] = v.potential_beta;
            p.set(0, 0, f.alpha_alpha);
            p.set(0, 1, f.alpha_beta);
            p.set(1, 1, f.beta_beta);
        }
    }
    Ok(())
}

/// Assemble density, gradient-invariant and mixed derivatives for GGAs.
fn gga(
    x: &impl GgaKernelFunctional,
    y: &[Vec<f64>; 7],
    restricted: bool,
    r: &mut [Raw],
) -> Result<()> {
    let n = r.len();
    let mut v = vec![GgaOutput::default(); n];
    if restricted {
        let mut f = vec![RestrictedGgaKernelOutput::default(); n];
        x.evaluate_restricted_batch(&y[0], &y[2], &mut v);
        x.evaluate_restricted_kernel_batch(&y[0], &y[2], &mut f)?;
        for ((p, v), f) in r.iter_mut().zip(v).zip(f) {
            p.energy = v.energy_density;
            p.v[0] = v.restricted_potential();
            p.v[2] = v.restricted_sigma_potential();
            p.set(0, 0, f.density_density);
            p.set(0, 2, f.density_sigma);
            p.set(2, 2, f.sigma_sigma);
        }
    } else {
        let mut f = vec![SpinGgaKernelOutput::default(); n];
        x.evaluate_batch(&y[0], &y[1], &y[2], &y[3], &y[4], &mut v);
        x.evaluate_spin_kernel_batch(&y[0], &y[1], &y[2], &y[3], &y[4], &mut f)?;
        for ((p, v), f) in r.iter_mut().zip(v).zip(f) {
            p.energy = v.energy_density;
            p.v = [
                v.potential_alpha,
                v.potential_beta,
                v.potential_sigma_aa,
                v.potential_sigma_ab,
                v.potential_sigma_bb,
                0.,
                0.,
            ];
            for i in 0..2 {
                for j in i..2 {
                    p.set(i, j, f.density_density[i][j]);
                }
                for j in 0..3 {
                    p.set(i, 2 + j, f.density_sigma[i][j]);
                }
            }
            for i in 0..3 {
                for j in i..3 {
                    p.set(2 + i, 2 + j, f.sigma_sigma[i][j]);
                }
            }
        }
    }
    Ok(())
}

/// Add the mixed kinetic-density blocks. The density Laplacian is not
/// among the variables handled by Behemoth's τ-dependent MGGA SCF path.
fn mgga(
    x: &impl MggaKernelFunctional,
    y: &[Vec<f64>; 7],
    restricted: bool,
    r: &mut [Raw],
) -> Result<()> {
    let n = r.len();
    let mut v = vec![MggaOutput::default(); n];
    if restricted {
        let mut f = vec![RestrictedMggaKernelOutput::default(); n];
        x.evaluate_restricted_batch(&y[0], &y[2], &y[5], &mut v);
        x.evaluate_restricted_kernel_batch(&y[0], &y[2], &y[5], &mut f)?;
        for ((p, v), f) in r.iter_mut().zip(v).zip(f) {
            p.energy = v.energy_density;
            p.v[0] = v.restricted_potential();
            p.v[2] = v.restricted_sigma_potential();
            p.v[5] = v.restricted_tau_potential();
            p.set(0, 0, f.density_density);
            p.set(0, 2, f.density_sigma);
            p.set(2, 2, f.sigma_sigma);
            p.set(0, 5, f.density_tau);
            p.set(2, 5, f.sigma_tau);
            p.set(5, 5, f.tau_tau);
        }
    } else {
        let mut f = vec![MggaKernelOutput::default(); n];
        x.evaluate_batch(&y[0], &y[1], &y[2], &y[3], &y[4], &y[5], &y[6], &mut v);
        x.evaluate_spin_kernel_batch(&y[0], &y[1], &y[2], &y[3], &y[4], &y[5], &y[6], &mut f)?;
        for ((p, v), f) in r.iter_mut().zip(v).zip(f) {
            p.energy = v.energy_density;
            p.v = [
                v.potential_alpha,
                v.potential_beta,
                v.potential_sigma_aa,
                v.potential_sigma_ab,
                v.potential_sigma_bb,
                v.potential_tau_alpha,
                v.potential_tau_beta,
            ];
            for i in 0..2 {
                for j in i..2 {
                    p.set(i, j, f.rho_rho(i, j));
                    p.set(5 + i, 5 + j, f.tau_tau(i, j));
                }
                for j in 0..3 {
                    p.set(i, 2 + j, f.rho_sigma(i, j));
                    p.set(2 + j, 5 + i, f.sigma_tau(j, i));
                }
                for j in 0..2 {
                    p.set(i, 5 + j, f.rho_tau(i, j));
                }
            }
            for i in 0..3 {
                for j in i..3 {
                    p.set(2 + i, 2 + j, f.sigma_sigma(i, j));
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Differentiate the independent first-derivative evaluator pointwise
    /// in Cartesian variables at non-collinear spin-density gradients.
    /// This catches missing σab factors and τ cross terms before any AO sums.
    #[test]
    fn libxc_kernel_in_cartesian_variables_matches_displaced_potentials() {
        for spec in [
            "lda_x+lda_c_vwn",
            "gga_x_pbe+gga_c_pbe",
            "hyb_gga_xc_pbeh",
            "mgga_x_r2scan+mgga_c_r2scan",
            "hyb_mgga_x_m06_2x+mgga_c_m06_2x",
            "hyb_mgga_x_m11+mgga_c_m11",
            "hyb_mgga_x_mn12_sx+mgga_c_mn12_sx",
            "hyb_mgga_x_wr2scan+mgga_c_r2scan",
            "hyb_mgga_xc_lc_tmlyp",
        ] {
            let (x, _, _) = Functional::parse(spec).unwrap();
            for spins in 1..=2 {
                let mut z = [0.; 10];
                for (s, src) in [
                    [0.38, 0.12, -0.05, 0.2, 0.56],
                    [0.2, 0.05, 0.12, -0.01, 0.29],
                ]
                .iter()
                .enumerate()
                .take(spins)
                {
                    z[s * x.stride()..(s + 1) * x.stride()].copy_from_slice(&src[..x.stride()]);
                }
                let p = x.evaluate(&[z], spins).unwrap().remove(0);
                let h = 2e-6;
                for i in 0..spins * x.stride() {
                    let mut a = z;
                    a[i] += h;
                    let mut b = z;
                    b[i] -= h;
                    let ab = x.evaluate(&[a, b], spins).unwrap();
                    let v = (ab[0].energy - ab[1].energy) / (2. * h);
                    assert!(
                        (v - p.v[i]).abs() < 2e-7 * (1. + v.abs()),
                        "{spec} spin count {spins}, v[{i}] {} vs {v}",
                        p.v[i]
                    );
                    for j in 0..spins * x.stride() {
                        let f = (ab[0].v[j] - ab[1].v[j]) / (2. * h);
                        assert!(
                            (f - p.f[i][j]).abs() < 3e-7 * (1. + f.abs()),
                            "{spec} spin count {spins}, f[{i},{j}] {} vs {f}",
                            p.f[i][j]
                        );
                    }
                }
            }
        }
    }
}
