//! Open-system density coefficients P, per spin: N=Re Tr(P S).
//!
//! The filled sea is integrated with the Hermitian part of complex Green
//! functions. A real-axis bias correction supplies reservoir injection. This
//! implements the supplied notes' Ozaki continued-fraction construction and
//! keeps true bound-state preparations separate from continuum occupations.

use super::algebra::{adjoint, eigh, hermitian, inverse, metric_power, trace, Complex, Matrix};
use super::integration::{integrate, IntegrationOptions};
use super::observables::KB_HARTREE;
use super::{solve, Device, Lead, Reservoir, SolveOptions};
use anyhow::{ensure, Result};
use ndarray::Array2;
use ndarray_linalg::{Eigh, UPLO};
use std::sync::{Mutex, OnceLock};

/// A specified bound-state pole residue and per-spin occupation. Residue
/// includes the denominator u†(S-dSigma/dE)u, not an ordinary Euclidean norm.
/// Multiple bound-state coherences need time propagation and are not represented.
#[derive(Clone, Debug)]
pub struct BoundState {
    pub energy: f64,
    pub occupation: f64,
    pub residue: Matrix,
}

/// Density components, permitting reference-lead and pole-count convergence
/// tests. This is a grand-canonical density; its trace is not forced to N/2.
#[derive(Debug)]
pub struct DensityResult {
    pub density: Matrix,
    pub reference: Matrix,
    pub bias_correction: Matrix,
    pub bound_correction: Matrix,
    pub electron_count: f64,
    pub bias_error_estimate: f64,
    pub bias_evaluations: usize,
}

/// The projected spectral sum rule M=(S_CC-sum S_Ca S_aa^-1 S_aC)^-1.
/// For wide-band model leads the correction vanishes and M=S_CC^-1.
/// Reject an indefinite combined overlap rather than silently normalizing it.
pub fn spectral_metric(device: &Device, leads: &[&dyn Lead]) -> Result<Matrix> {
    let mut s = device.overlap().clone();
    for lead in leads {
        ensure!(
            lead.dimension() == device.dimension(),
            "lead/device dimensions differ"
        );
        let l = lead.overlap_correction()?;
        hermitian(&l, "lead overlap correction")?;
        ensure!(l.dim() == s.dim(), "overlap correction shape mismatch");
        s -= &l;
    }
    metric_power(&s, -1.0, 0.0)
}

/// Dimensionless positive poles xi and residues r of the order-m Fermi
/// approximation. Diagonalize the specified real 2m tridiagonal matrix, then
/// xi=1/b and r=|u_1|²/(4 b²). All m positive eigenvalues must be retained.
/// The dimensionless table depends only on order, not temperature, density,
/// spin, or bias. Cache the most recent table to avoid repeating a large
/// eigensolve on every open-SCF step. Only the small pole/residue list survives;
/// the real eigenvector workspace is released immediately after construction.
pub fn fermi_poles(order: usize) -> Result<Vec<(f64, f64)>> {
    ensure!(
        order > 0 && order <= 4096,
        "Fermi pole order must be in 1..=4096"
    );
    type PoleTable = Option<(usize, Vec<(f64, f64)>)>;
    static CACHE: OnceLock<Mutex<PoleTable>> = OnceLock::new();
    let mut cache = CACHE
        .get_or_init(|| Mutex::new(None))
        .lock()
        .map_err(|_| anyhow::anyhow!("Fermi pole cache lock poisoned"))?;
    if let Some((cached_order, poles)) = cache.as_ref() {
        if *cached_order == order {
            return Ok(poles.clone());
        }
    }
    // This Jacobi matrix is strictly real; a complex eigensolver needlessly
    // doubles its storage and costs substantially more at heavy-basis orders.
    let mut l = Array2::<f64>::zeros((2 * order, 2 * order));
    for j in 1..2 * order {
        let a = 1.0 / (2.0 * (((2 * j - 1) * (2 * j + 1)) as f64).sqrt());
        l[(j - 1, j)] = a;
        l[(j, j - 1)] = a;
    }
    let (b, u) = l.eigh(UPLO::Upper)?;
    let poles: Vec<_> = b
        .iter()
        .enumerate()
        .filter(|(_, v)| **v > 0.0)
        .map(|(i, &v)| (1.0 / v, u[(0, i)].powi(2) / (4.0 * v * v)))
        .collect();
    ensure!(
        poles.len() == order,
        "Fermi pole eigensystem lost a positive pole"
    );
    *cache = Some((order, poles.clone()));
    Ok(poles)
}

/// Reference density M/2 + kT sum r[G(mu+i xi kT)+G†]. The matrix
/// Hermitian part is essential for complex orbitals; element-wise real parts
/// would remove physical off-diagonal phases. Use the PRESENT biased H/leads.
/// Doubling pole order must converge density over the complete retained band.
pub fn equilibrium_density(
    device: &Device,
    leads: &[&dyn Lead],
    reference: Reservoir,
    order: usize,
) -> Result<Matrix> {
    reference.validate()?;
    ensure!(reference.temperature_kelvin>0.0,"Fermi pole integration needs positive reference temperature; use direct real-axis integration at zero temperature");
    let kt = KB_HARTREE * reference.temperature_kelvin;
    let mut p = spectral_metric(device, leads)?.mapv(|v| v * 0.5);
    for (xi, r) in fermi_poles(order)? {
        let z = Complex::new(reference.chemical_potential, xi * kt);
        let mut k = device.pencil(z);
        for lead in leads {
            let sigma = lead.retarded(z)?;
            ensure!(sigma.dim() == k.dim(), "self-energy shape mismatch");
            k -= &sigma;
        }
        let g = inverse(&k)?;
        p += &(&g + adjoint(&g)).mapv(|v| v * (kt * r));
    }
    hermitian(&p, "reference density")?;
    Ok(p)
}

/// Integrate the continuum directly over a caller-controlled real interval.
/// Deep tails and narrow levels require interval/grid convergence; a strictly
/// bound state has no injectivity and is deliberately absent from this result.
pub fn continuum_density(
    device: &Device,
    leads: &[&dyn Lead],
    reservoirs: &[Reservoir],
    panels: &[f64],
    solver: SolveOptions,
    quadrature: IntegrationOptions,
) -> Result<super::integration::Integral> {
    ensure!(
        leads.len() == reservoirs.len(),
        "reservoir/lead count mismatch"
    );
    for r in reservoirs {
        r.validate()?;
    }
    integrate(panels, quadrature, |energy| {
        let point = solve(device, leads, energy, solver)?;
        let mut p = Matrix::zeros(point.green.dim());
        for (r, a) in reservoirs.iter().zip(&point.injectivities) {
            p += &a.mapv(|v| v * r.occupation(energy).unwrap() / (2.0 * std::f64::consts::PI));
        }
        Ok(p)
    })
}

/// Finite-bias density using a selectable reference lead and controlled bias
/// panels. Bound states must be supplied with their preparation if their
/// occupations differ from f_reference; an empty list uses that equilibrium
/// reference filling for all decoupled levels. This convention is explicit and
/// must not be interpreted as a unique bias-selected bound-state occupation.
pub fn nonequilibrium_density(
    device: &Device,
    leads: &[&dyn Lead],
    reservoirs: &[Reservoir],
    reference_lead: usize,
    order: usize,
    panels: &[f64],
    bound_states: &[BoundState],
    solver: SolveOptions,
    quadrature: IntegrationOptions,
) -> Result<DensityResult> {
    solver.validate()?;
    ensure!(
        leads.len() == reservoirs.len() && reference_lead < reservoirs.len(),
        "invalid density reservoirs/reference"
    );
    for r in reservoirs {
        r.validate()?;
    }
    let r0 = reservoirs[reference_lead];
    let reference = equilibrium_density(device, leads, r0, order)?;
    let correction = integrate(panels, quadrature, |energy| {
        let mut p = Matrix::zeros(reference.dim());
        let f0 = r0.occupation(energy)?;
        let differences = reservoirs
            .iter()
            .map(|r| Ok(r.occupation(energy)? - f0))
            .collect::<Result<Vec<f64>>>()?;
        // The entire equilibrium correction, and filled/empty bias tails,
        // can have exactly zero Fermi weights. No resolvent is needed there;
        // this is an exact zero check, not a physical tail cutoff.
        if differences.iter().all(|v| *v == 0.0) {
            return Ok(p);
        }
        let point = solve(device, leads, energy, solver)?;
        for (df, a) in differences.iter().zip(&point.injectivities) {
            p += &a.mapv(|v| v * df / (2.0 * std::f64::consts::PI));
        }
        Ok(p)
    })?;
    let mut bound_correction = Matrix::zeros(reference.dim());
    for state in bound_states {
        ensure!(
            state.energy.is_finite()
                && state.occupation.is_finite()
                && (0.0..=1.0).contains(&state.occupation)
                && state.residue.dim() == reference.dim(),
            "invalid bound-state occupation/residue"
        );
        let (e, _) = eigh(&state.residue)?;
        ensure!(
            e[0] >= -1e-12,
            "bound-state residue is not positive semidefinite"
        );
        bound_correction += &state
            .residue
            .mapv(|v| v * (state.occupation - r0.occupation(state.energy).unwrap()));
    }
    let density = &reference + &correction.value + &bound_correction;
    hermitian(&density, "nonequilibrium density")?;
    let electron_count = trace(&density.dot(device.overlap())).re;
    Ok(DensityResult {
        density,
        reference,
        bias_correction: correction.value,
        bound_correction,
        electron_count,
        bias_error_estimate: correction.estimated_error,
        bias_evaluations: correction.evaluations,
    })
}
