//! Elastic Keldysh observables, per spin, with explicit metric and current signs.

use super::algebra::{
    adjoint, finite, inverse, norm, solve_panel, trace_product, width_factor, Complex, Matrix,
};
use super::{Device, Lead};
use anyhow::{ensure, Result};

/// Hartree to electronvolt (CODATA 2022 precision sufficient for reporting).
pub const HARTREE_TO_EV: f64 = 27.211386245981;
/// Boltzmann constant in hartree/K.
pub const KB_HARTREE: f64 = 3.166811563455608e-6;
/// e^2/h in microSiemens, one spin channel; e and h are exact SI constants.
pub const CONDUCTANCE_MICROSIEMENS: f64 = 1.602176634e-19 * 1.602176634e-19 / 6.62607015e-34 * 1e6;

/// Equilibrium filling of one reservoir. Chemical potential is hartree;
/// temperature is Kelvin. Bias sign follows mu_tip-mu_sample=+e V.
#[derive(Clone, Copy, Debug)]
pub struct Reservoir {
    pub chemical_potential: f64,
    pub temperature_kelvin: f64,
}
impl Reservoir {
    /// Validate occupations before integration, including T=0 as a step.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.chemical_potential.is_finite()
                && self.temperature_kelvin.is_finite()
                && self.temperature_kelvin >= 0.0,
            "invalid reservoir chemical potential or temperature"
        );
        Ok(())
    }
    /// Stable Fermi function, including exponentially small tails without
    /// overflow. At the zero-temperature step the symmetric value is 1/2.
    pub fn occupation(&self, energy: f64) -> Result<f64> {
        self.validate()?;
        ensure!(energy.is_finite(), "nonfinite Fermi energy");
        if self.temperature_kelvin == 0.0 {
            return Ok(if energy < self.chemical_potential {
                1.0
            } else if energy > self.chemical_potential {
                0.0
            } else {
                0.5
            });
        }
        let x = (energy - self.chemical_potential) / (KB_HARTREE * self.temperature_kelvin);
        Ok(if x >= 0.0 {
            let e = (-x).exp();
            e / (1.0 + e)
        } else {
            1.0 / (1.0 + x.exp())
        })
    }
}

/// Numerical retarded regulator and permitted negative-width roundoff,
/// in hartree. Eta is absorption without injection; it is not temperature
/// or a physical contact width. Converge eta independently of the quadrature.
#[derive(Clone, Copy, Debug)]
pub struct SolveOptions {
    pub eta: f64,
    pub negative_width_tolerance: f64,
}
impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            eta: 1e-9,
            negative_width_tolerance: 1e-10,
        }
    }
}

impl SolveOptions {
    /// Validate numerical regulators even when the physical Fermi weight is
    /// zero and the caller can skip a resolvent. Eta=0 is allowed for leads
    /// whose real-axis retarded value exists, such as a wide-band contact.
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.eta.is_finite() && self.eta >= 0.0,
            "invalid retarded eta"
        );
        ensure!(
            self.negative_width_tolerance.is_finite() && self.negative_width_tolerance >= 0.0,
            "invalid negative-width tolerance"
        );
        Ok(())
    }
}

/// Full Green-function data for density and diagnostics at one real energy.
/// `transmissions[(a,b)]` means b -> a; diagonal entries are zero.
#[derive(Debug)]
pub struct TransportPoint {
    pub green: Matrix,
    pub spectral: Matrix,
    pub injectivities: Vec<Matrix>,
    pub broadenings: Vec<Matrix>,
    pub transmissions: ndarray::Array2<f64>,
    pub minimum_broadenings: Vec<f64>,
    pub spectral_residual: f64,
    pub solve_residual: f64,
    pub density_of_states: f64,
}

/// Assemble a checked pencil and physical broadening factors at one energy.
/// Negative-width tolerance is explicit: finite-eta nonorthogonal lead
/// vertices may violate passivity at order eta, so errors must trigger an eta
/// convergence study rather than blanket absolute-value corrections.
fn assemble(
    device: &Device,
    leads: &[&dyn Lead],
    energy: f64,
    options: SolveOptions,
) -> Result<(Matrix, Vec<Matrix>, Vec<Matrix>, Vec<f64>)> {
    ensure!(
        energy.is_finite() && options.eta.is_finite() && options.eta >= 0.0,
        "invalid real solve energy or eta"
    );
    ensure!(
        options.negative_width_tolerance.is_finite() && options.negative_width_tolerance >= 0.0,
        "invalid broadening tolerance"
    );
    let z = Complex::new(energy, options.eta);
    let mut k = device.pencil(z);
    let mut gammas = Vec::new();
    let mut factors = Vec::new();
    let mut minima = Vec::new();
    for lead in leads {
        ensure!(
            lead.dimension() == device.dimension(),
            "lead/device dimensions differ"
        );
        let sigma = lead.retarded(z)?;
        finite(&sigma, "retarded self-energy")?;
        ensure!(
            sigma.dim() == k.dim(),
            "self-energy shape differs from device"
        );
        let gamma = (&sigma - adjoint(&sigma)).mapv(|v| Complex::new(0.0, 1.0) * v);
        let (w, minimum) = if let Some((factor, minimum)) = lead.constant_width_factor() {
            ensure!(
                minimum >= -options.negative_width_tolerance,
                "lead is not passive: minimum broadening {minimum:.6e} hartree"
            );
            (factor.clone(), minimum)
        } else {
            width_factor(&gamma, options.negative_width_tolerance)?
        };
        k -= &sigma;
        gammas.push(gamma);
        factors.push(w);
        minima.push(minimum);
    }
    Ok((k, gammas, factors, minima))
}

/// Positive Landauer transmission from `source` to `drain`, per spin. Only
/// contact columns X=K^-1 W_source are solved, and T=||W_drain† X||_F².
/// No extra overlap factors enter this trace; all metric factors are already
/// in K and the covariant self-energies. Multiple channels can sum above one.
pub fn transmission(
    device: &Device,
    leads: &[&dyn Lead],
    energy: f64,
    source: usize,
    drain: usize,
    options: SolveOptions,
) -> Result<f64> {
    ensure!(
        source < leads.len() && drain < leads.len() && source != drain,
        "invalid source/drain indices"
    );
    let (k, _, w, _) = assemble(device, leads, energy, options)?;
    if w[source].ncols() == 0 || w[drain].ncols() == 0 {
        return Ok(0.0);
    }
    let x = solve_panel(&k, &w[source])?;
    Ok(adjoint(&w[drain])
        .dot(&x)
        .iter()
        .map(|z| z.norm_sqr())
        .sum())
}

/// Full elastic solve, including A=i(G-G†), A_a=G Gamma_a G†, and an
/// independent identity check A=sum A_a+2 eta G S G†. The total DOS is
/// Re Tr(S A)/(2 pi) in the explicit-region population convention, per spin.
pub fn solve(
    device: &Device,
    leads: &[&dyn Lead],
    energy: f64,
    options: SolveOptions,
) -> Result<TransportPoint> {
    let (k, gammas, w, minima) = assemble(device, leads, energy, options)?;
    let green = inverse(&k)?;
    let ga = adjoint(&green);
    let spectral = (&green - &ga).mapv(|v| Complex::new(0.0, 1.0) * v);
    let injectivities: Vec<_> = gammas
        .iter()
        .map(|gamma| green.dot(gamma).dot(&ga))
        .collect();
    let mut expected = green
        .dot(device.overlap())
        .dot(&ga)
        .mapv(|v| v * 2.0 * options.eta);
    for a in &injectivities {
        expected += a;
    }
    let spectral_residual = norm(&(&spectral - &expected)) / norm(&spectral).max(1e-30);
    let solve_residual = norm(&(k.dot(&green) - Matrix::eye(device.dimension())))
        / (device.dimension() as f64).sqrt();
    let mut transmissions = ndarray::Array2::zeros((leads.len(), leads.len()));
    for a in 0..leads.len() {
        for b in 0..leads.len() {
            if a != b {
                transmissions[(a, b)] = adjoint(&w[a])
                    .dot(&green)
                    .dot(&w[b])
                    .iter()
                    .map(|z| z.norm_sqr())
                    .sum();
            }
        }
    }
    let density_of_states =
        trace_product(device.overlap(), &spectral).re / (2.0 * std::f64::consts::PI);
    Ok(TransportPoint {
        green,
        spectral,
        injectivities,
        broadenings: gammas,
        transmissions,
        minimum_broadenings: minima,
        spectral_residual,
        solve_residual,
        density_of_states,
    })
}

impl TransportPoint {
    /// Continuum Keldysh functions G< = i sum f_a A_a and G> = -i sum
    /// (1-f_a) A_a. Bound-state preparation is handled separately in density.
    /// Numerical eta has no occupation and is deliberately not treated as a lead.
    pub fn keldysh(&self, energy: f64, reservoirs: &[Reservoir]) -> Result<(Matrix, Matrix)> {
        ensure!(
            reservoirs.len() == self.injectivities.len(),
            "reservoir count differs from lead count"
        );
        let mut lesser = Matrix::zeros(self.green.dim());
        let mut greater = lesser.clone();
        for (r, a) in reservoirs.iter().zip(&self.injectivities) {
            let f = r.occupation(energy)?;
            lesser += &a.mapv(|v| Complex::new(0.0, f) * v);
            greater += &a.mapv(|v| Complex::new(0.0, -(1.0 - f)) * v);
        }
        Ok((lesser, greater))
    }

    /// Independent lead collision integrands Re Tr(Sigma_a< G> - Sigma_a> G<).
    /// Positive values denote electron inflow from that lead, multiplied by +e
    /// when integrated. Do not define the second current as minus the first:
    /// their sum is a meaningful continuity check at finite eta/resolution.
    pub fn lead_current_integrands(
        &self,
        energy: f64,
        reservoirs: &[Reservoir],
    ) -> Result<Vec<f64>> {
        let (lesser, greater) = self.keldysh(energy, reservoirs)?;
        reservoirs
            .iter()
            .zip(&self.broadenings)
            .map(|(r, g)| {
                let f = r.occupation(energy)?;
                let sl = g.mapv(|v| Complex::new(0.0, f) * v);
                let sg = g.mapv(|v| Complex::new(0.0, -(1.0 - f)) * v);
                Ok((trace_product(&sl, &greater) - trace_product(&sg, &lesser)).re)
            })
            .collect()
    }
}
