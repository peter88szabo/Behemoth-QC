//! Fully dressed, steady-state Dyson/Keldysh iteration in a fixed active space.

use super::super::algebra::{
    adjoint, hermitian, inverse, metric_power, norm, trace, width_factor, Complex, Matrix,
};
use super::super::observables::{CONDUCTANCE_MICROSIEMENS, HARTREE_TO_EV};
use super::super::{Device, Lead, Reservoir};
use super::{
    causal_retarded, correlation_self_energy, exchange, polarization, screened_interaction,
    EnergyMesh, Interaction, Keldysh,
};
use anyhow::{bail, ensure, Result};
use std::f64::consts::PI;

/// A fixed active subspace of the orthonormal device. Columns of `active`
/// obey U†U=I. The reference XC matrices are in THAT active basis, in hartree;
/// they are subtracted before adding exchange/correlation, while XC outside
/// the active space remains frozen. For an HF reference these matrices must
/// contain the matching projected Fock exchange instead of semilocal XC.
pub struct GwProblem {
    pub devices: [Device; 2],
    pub active: Matrix,
    pub interaction: Interaction,
    pub reference_xc: [Matrix; 2],
    pub initial_density: [Matrix; 2],
}

/// Convergence thresholds are independent of grid/window convergence. Sigma
/// tolerance is hartree; currents are microampere. The spectral-sum tolerance
/// rejects missing tails or bound states instead of renormalizing their charge.
#[derive(Clone, Copy, Debug)]
pub struct GwOptions {
    pub max_iterations: usize,
    pub mixing: f64,
    pub self_energy_tolerance: f64,
    pub density_tolerance: f64,
    pub current_tolerance: f64,
    pub continuity_tolerance: f64,
    pub spectral_sum_tolerance: f64,
    pub eta: f64,
    pub overlap_floor: f64,
    pub negative_width_tolerance: f64,
    pub print_iterations: bool,
}
impl Default for GwOptions {
    fn default() -> Self {
        Self {
            max_iterations: 150,
            mixing: 0.3,
            self_energy_tolerance: 1e-8,
            density_tolerance: 1e-8,
            current_tolerance: 1e-6,
            continuity_tolerance: 1e-6,
            spectral_sum_tolerance: 0.03,
            eta: 1e-10,
            overlap_floor: 1e-10,
            negative_width_tolerance: 1e-10,
            print_iterations: false,
        }
    }
}

/// Diagnostics from one actual dressed-G evaluation. Both reservoir currents
/// are independent collision integrals; the second is never inferred by sign.
#[derive(Clone, Debug)]
pub struct GwIteration {
    pub iteration: usize,
    pub self_energy_residual: f64,
    pub density_residual: f64,
    pub lead_currents_microampere: [f64; 2],
    pub current_change: f64,
    pub spectral_sum_error: f64,
    pub keldysh_identity_error: f64,
    pub electron_count: f64,
}

/// Converged Green functions in the orthonormal device and densities in native
/// AO coefficient convention. No equilibrium quasiparticle substitution is
/// made: G< and G> include the correlation injection and removal self-energies.
pub struct GwResult {
    pub retarded: [Vec<Matrix>; 2],
    pub keldysh: [Keldysh; 2],
    pub densities: [Matrix; 2],
    pub history: Vec<GwIteration>,
    pub correlation_self_energy: [Keldysh; 2],
}

/// Cached electrode matrices in the orthonormal device, all at the SAME z.
struct ContactPoint {
    retarded: Matrix,
    lesser: Vec<Matrix>,
    greater: Vec<Matrix>,
}

/// Check the active basis, densities and reference double-counting matrices
/// once. The real-orbital restriction matches the RI vertex convention.
fn validate(problem: &GwProblem, mesh: EnergyMesh, options: GwOptions) -> Result<()> {
    mesh.validate()?;
    let n = problem.devices[0].dimension();
    let a = problem.interaction.dimension();
    ensure!(
        problem.devices[1].dimension() == n
            && norm(&(problem.devices[0].overlap() - problem.devices[1].overlap())) < 1e-12,
        "GW spin channels must use one AO metric"
    );
    ensure!(
        problem.active.dim() == (n, a)
            && problem
                .active
                .iter()
                .all(|v| v.re.is_finite() && v.im.abs() < 1e-12),
        "GW active projection must have real orthonormal columns"
    );
    ensure!(
        norm(&(adjoint(&problem.active).dot(&problem.active) - Matrix::eye(a))) < 1e-9,
        "GW active projection is not an isometry"
    );
    for p in &problem.initial_density {
        hermitian(p, "GW initial density")?;
        ensure!(p.dim() == (n, n), "GW initial density shape mismatch");
    }
    for v in &problem.reference_xc {
        hermitian(v, "GW reference active XC")?;
        ensure!(v.dim() == (a, a), "GW reference XC shape mismatch");
    }
    ensure!(
        mesh.points
            .checked_mul(n * n)
            .map_or(false, |v| v <= 4_000_000),
        "dense GW device-energy storage exceeds its reference memory budget"
    );
    ensure!(
        options.max_iterations > 0
            && options.mixing.is_finite()
            && options.mixing > 0.0
            && options.mixing <= 1.0,
        "invalid GW iteration/mixing settings"
    );
    ensure!(
        [
            options.self_energy_tolerance,
            options.density_tolerance,
            options.current_tolerance,
            options.continuity_tolerance,
            options.spectral_sum_tolerance
        ]
        .iter()
        .all(|v| v.is_finite() && *v > 0.0),
        "invalid GW convergence tolerances"
    );
    ensure!(
        options.eta.is_finite() && options.eta >= 0.0,
        "invalid GW eta"
    );
    Ok(())
}

/// Iterate G -> Pi -> W -> Sigma_c and exchange/Hartree -> G to a common
/// fixed point. `hartree` receives the complete complex native AO spin
/// densities and returns a FULL DEVICE Hartree/electrode potential CHANGE
/// relative to the reference, in hartree. For a model use `hartree_change`;
/// for a Gaussian junction use the Poisson boundary construction, not a
/// second simultaneous molecular J response.
///
/// This initial dense GW route requires orthogonal device–lead interfaces.
/// A nonzero eliminated overlap changes the projected anticommutator away
/// from I; merely applying S_CC^-1/2 is then insufficient for canonical GW.
/// Such models must first orthogonalize the full junction/lead partition.
pub fn solve_self_consistent<F>(
    problem: &GwProblem,
    leads: [&[&dyn Lead]; 2],
    reservoirs: &[Reservoir],
    mesh: EnergyMesh,
    options: GwOptions,
    mut hartree: F,
) -> Result<GwResult>
where
    F: FnMut(&[Matrix; 2]) -> Result<Matrix>,
{
    validate(problem, mesh, options)?;
    ensure!(
        reservoirs.len() == 2 && leads.iter().all(|l| l.len() == 2),
        "GW requires two reservoirs in each spin channel"
    );
    for r in reservoirs {
        r.validate()?;
    }
    let n = problem.devices[0].dimension();
    let a = problem.interaction.dimension();
    let u = &problem.active;
    let ut = adjoint(u);
    let x = metric_power(problem.devices[0].overlap(), -0.5, options.overlap_floor)?;
    let sqrt = metric_power(problem.devices[0].overlap(), 0.5, options.overlap_floor)?;
    let project_density = |p: &Matrix| ut.dot(&sqrt.dot(p).dot(&sqrt)).dot(u);
    let h0 = problem
        .devices
        .each_ref()
        .map(|d| x.dot(d.hamiltonian()).dot(&x));
    let mut contacts: [Vec<ContactPoint>; 2] = [Vec::new(), Vec::new()];
    for s in 0..2 {
        for lead in leads[s] {
            ensure!(lead.dimension()==n && norm(&lead.overlap_correction()?)<1e-12,"GW requires orthogonal device-lead overlap; orthogonalize the complete partition first");
        }
        for i in 0..mesh.points {
            let energy = mesh.energy(i);
            let z = Complex::new(energy, options.eta);
            let mut retarded = Matrix::zeros((n, n));
            let mut lesser = Vec::new();
            let mut greater = Vec::new();
            for (lead, r) in leads[s].iter().zip(reservoirs) {
                let sigma = x.dot(&lead.retarded(z)?).dot(&x);
                let gamma = (&sigma - adjoint(&sigma)).mapv(|v| Complex::new(0.0, 1.0) * v);
                width_factor(&gamma, options.negative_width_tolerance)?;
                let f = r.occupation(energy)?;
                lesser.push(gamma.mapv(|v| Complex::new(0.0, f) * v));
                greater.push(gamma.mapv(|v| Complex::new(0.0, -(1.0 - f)) * v));
                retarded += &sigma;
            }
            contacts[s].push(ContactPoint {
                retarded,
                lesser,
                greater,
            });
        }
    }
    let mut old_density = problem.initial_density.clone();
    let mut old_currents = [f64::INFINITY; 2];
    let mut history = Vec::new();
    let mut sigma = [
        Keldysh::zeros(mesh.points, a),
        Keldysh::zeros(mesh.points, a),
    ];
    let make_static = |density: &[Matrix; 2], potential: Matrix| -> Result<[Matrix; 2]> {
        hermitian(&potential, "GW Hartree/boundary change")?;
        ensure!(
            potential.dim() == (n, n),
            "GW Hartree callback shape mismatch"
        );
        let vh = x.dot(&potential).dot(&x);
        let mut h = h0.clone();
        for s in 0..2 {
            h[s] = &h[s]
                + &vh
                + u.dot(
                    &(exchange(&problem.interaction, &project_density(&density[s]))?
                        - &problem.reference_xc[s]),
                )
                .dot(&ut);
        }
        Ok(h)
    };
    let mut static_h = make_static(&old_density, hartree(&old_density)?)?;
    for iteration in 1..=options.max_iterations {
        let sr = [
            causal_retarded(mesh, &sigma[0])?,
            causal_retarded(mesh, &sigma[1])?,
        ];
        let mut gr: [Vec<Matrix>; 2] = [Vec::new(), Vec::new()];
        let mut g = [
            Keldysh::zeros(mesh.points, n),
            Keldysh::zeros(mesh.points, n),
        ];
        let mut active_g = [
            Keldysh::zeros(mesh.points, a),
            Keldysh::zeros(mesh.points, a),
        ];
        let mut density = [Matrix::zeros((n, n)), Matrix::zeros((n, n))];
        let mut currents = [0.0; 2];
        let mut sum_error = 0.0_f64;
        let mut identity_error = 0.0_f64;
        for s in 0..2 {
            let mut spectral_sum = Matrix::zeros((n, n));
            let mut p_orth = Matrix::zeros((n, n));
            for i in 0..mesh.points {
                let c = &contacts[s][i];
                let pencil = Matrix::eye(n).mapv(|v| v * Complex::new(mesh.energy(i), options.eta))
                    - &static_h[s]
                    - &c.retarded
                    - u.dot(&sr[s][i]).dot(&ut);
                let r = inverse(&pencil)?;
                let ra = adjoint(&r);
                let sl = &c.lesser[0] + &c.lesser[1] + u.dot(&sigma[s].lesser[i]).dot(&ut);
                let sg = &c.greater[0] + &c.greater[1] + u.dot(&sigma[s].greater[i]).dot(&ut);
                g[s].lesser[i] = r.dot(&sl).dot(&ra);
                g[s].greater[i] = r.dot(&sg).dot(&ra);
                active_g[s].lesser[i] = ut.dot(&g[s].lesser[i]).dot(u);
                active_g[s].greater[i] = ut.dot(&g[s].greater[i]).dot(u);
                let spectral = (&r - &ra).mapv(|v| Complex::new(0.0, 1.0) * v);
                identity_error = identity_error.max(
                    norm(&(&r - &ra - &g[s].greater[i] + &g[s].lesser[i]))
                        / (1.0 + norm(&spectral)),
                );
                spectral_sum += &spectral.mapv(|v| v * mesh.step / (2.0 * PI));
                p_orth += &g[s].lesser[i].mapv(|v| Complex::new(0.0, -mesh.step / (2.0 * PI)) * v);
                for lead in 0..2 {
                    currents[lead] += trace(
                        &(c.lesser[lead].dot(&g[s].greater[i])
                            - c.greater[lead].dot(&g[s].lesser[i])),
                    )
                    .re * mesh.step
                        * HARTREE_TO_EV
                        * CONDUCTANCE_MICROSIEMENS;
                }
                gr[s].push(r);
            }
            sum_error = sum_error.max(norm(&(spectral_sum - Matrix::eye(n))) / (n as f64).sqrt());
            density[s] = x.dot(&p_orth).dot(&x);
            hermitian(&density[s], "GW integrated density")?;
        }
        let pi = polarization(mesh, &problem.interaction, &active_g)?;
        let (_, w) = screened_interaction(mesh.transfers(), &pi)?;
        let proposed = [
            correlation_self_energy(mesh, &problem.interaction, &active_g[0], &w)?,
            correlation_self_energy(mesh, &problem.interaction, &active_g[1], &w)?,
        ];
        let next_h = make_static(&density, hartree(&density)?)?;
        let mut sigma_error = 0.0_f64;
        for s in 0..2 {
            sigma_error = sigma_error.max(norm(&(&next_h[s] - &static_h[s])) / (n as f64).sqrt());
            for i in 0..mesh.points {
                sigma_error = sigma_error
                    .max(norm(&(&proposed[s].lesser[i] - &sigma[s].lesser[i])) / (a as f64).sqrt())
                    .max(
                        norm(&(&proposed[s].greater[i] - &sigma[s].greater[i])) / (a as f64).sqrt(),
                    );
            }
        }
        let density_error = ((0..2)
            .map(|s| norm(&sqrt.dot(&(&density[s] - &old_density[s])).dot(&sqrt)).powi(2))
            .sum::<f64>()
            / (2 * n) as f64)
            .sqrt();
        let current_change = (0..2)
            .map(|i| (currents[i] - old_currents[i]).abs())
            .fold(0.0, f64::max);
        let count = density
            .iter()
            .map(|p| trace(&p.dot(problem.devices[0].overlap())).re)
            .sum();
        if options.print_iterations {
            println!("  GW {iteration:3}: dSigma={sigma_error:.3e} Eh dP={density_error:.3e} I=({:+.7e},{:+.7e}) uA sum={:+.3e} spectral={sum_error:.3e}",currents[0],currents[1],currents.iter().sum::<f64>());
        }
        history.push(GwIteration {
            iteration,
            self_energy_residual: sigma_error,
            density_residual: density_error,
            lead_currents_microampere: currents,
            current_change,
            spectral_sum_error: sum_error,
            keldysh_identity_error: identity_error,
            electron_count: count,
        });
        if sigma_error < options.self_energy_tolerance
            && density_error < options.density_tolerance
            && current_change < options.current_tolerance
            && currents.iter().sum::<f64>().abs() < options.continuity_tolerance
        {
            ensure!(sum_error<options.spectral_sum_tolerance,"GW spectral sum error {sum_error:.3e} exceeds {:.3e}; widen/refine energy mesh or resolve bound states",options.spectral_sum_tolerance);
            ensure!(
                identity_error < 1e-5,
                "GW Keldysh identity error {identity_error:.3e}; reduce eta and resolve contacts"
            );
            return Ok(GwResult {
                retarded: gr,
                keldysh: g,
                densities: density,
                history,
                correlation_self_energy: sigma,
            });
        }
        for s in 0..2 {
            static_h[s] = static_h[s].mapv(|v| v * (1.0 - options.mixing))
                + next_h[s].mapv(|v| v * options.mixing);
            for i in 0..mesh.points {
                sigma[s].lesser[i] = sigma[s].lesser[i].mapv(|v| v * (1.0 - options.mixing))
                    + proposed[s].lesser[i].mapv(|v| v * options.mixing);
                sigma[s].greater[i] = sigma[s].greater[i].mapv(|v| v * (1.0 - options.mixing))
                    + proposed[s].greater[i].mapv(|v| v * options.mixing);
            }
        }
        old_density = density;
        old_currents = currents;
    }
    let last = history.last().unwrap();
    bail!("nonequilibrium GW failed after {} iterations: dSigma {:.3e}, dP {:.3e}, current sum {:.3e} microampere",options.max_iterations,last.self_energy_residual,last.density_residual,last.lead_currents_microampere.iter().sum::<f64>())
}
