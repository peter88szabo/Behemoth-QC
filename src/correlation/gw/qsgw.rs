//! Quasiparticle-self-consistent GW (`qsGW`), closed shell.
//!
//! # What this changes that `evGW` does not
//!
//! [`super::evgw`] iterates eigen*values*. The orbitals it was handed stay put,
//! so the excitation densities `rho(p,q,m)` and the screened interaction `W`
//! built from them still carry the reference functional's orbitals. That is
//! why a `BSE@evGW` spectrum still moves when the starting point changes,
//! even though the `evGW` gap barely does: the BSE kernel is built from `W`,
//! and `W` is built from orbitals nobody updated.
//!
//! `qsGW` updates them. Each cycle builds a static Hermitian effective
//! self-energy and puts it in the Fock matrix in place of the reference's
//! exchange-correlation potential:
//!
//! ```text
//! Sig~   = (Sig_c + Sig_c^T) / 2          in the molecular-orbital basis
//! Sig~AO = S C Sig~ C^T S
//! F      = H_core + J[P] - K[P]/2 + Sig~AO
//! F C'   = S C' e'
//! ```
//!
//! and iterates `C` and `e` together until the largest absolute element
//! of the unmixed canonical residual `C^T F C - diag(e)` is below the
//! requested tolerance in hartree. An occupied-virtual commutator alone
//! would leave the orbital energies and screening underdetermined.
//!
//! # Why this is starting-point independent by construction
//!
//! Note what is *not* in that Fock matrix: no `v_xc`, no exact-exchange
//! fraction taken from a functional, no `Sig_x - v_xc` correction. The
//! converged `F` is built from exact exchange and the GW self-energy alone.
//! A Kohn-Sham reference therefore contributes nothing but the initial guess
//! for `C`, and a Hartree-Fock one contributes nothing but a different initial
//! guess. Where `evGW` reduces the starting-point dependence, `qsGW` removes
//! it -- any residue is the iteration failing to reach the same fixed point,
//! not the method remembering where it began.
//!
//! That is also why `qsGW` is the expensive one. The orbitals move every
//! cycle, so the integral transform that `evGW` does once has to be redone
//! each time, and each cycle costs a full one-shot GW plus a Fock build.
//!
//! # The symmetrisation
//!
//! `Sig_c(p,q)` is evaluated at `w = e_p` and `Sig_c(q,p)` at `w = e_q`, so
//! the matrix is not symmetric and cannot be added to a Fock matrix as it
//! stands. See [`super::self_energy_matrix::symmetrised`] for what the average
//! means.

use std::time::Instant;

use anyhow::{bail, ensure, Result};
use ndarray::Array2;

use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::numeric::linalg::{Backend, LinAlg};
use crate::solver::diis::Diis;

use super::evgw::{EvGwIteration, EvGwOptions, EvGwTimings};
use super::excitation_density::excitation_density_split;
use super::g0w0::{G0W0Options, G0W0Result};
use super::gw_timings::GwTimings;
use super::integrals::GwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::orbital_windows::GwOrbitalWindows;
use super::quasiparticle::{no_static_shift, solve_quasiparticle_equation};
use super::reference::GwReference;
use super::screening::direct_rpa_screening;
use super::self_energy::SpectralSelfEnergy;
use super::self_energy_matrix::{
    correlation_matrix, correlation_matrix_srg, embed_in_full_basis, molecular_to_atomic, symmetrised,
    QsRegularization,
};

/// The closed-shell self-energy prefactor: one spin sum.
const RESTRICTED_PREFACTOR: f64 = 2.0;

/// Everything `qsGW` needs from the converged mean field.
///
/// Passed as a bundle rather than as a concrete result type so the Hartree-Fock
/// and Kohn-Sham paths share one driver: `qsGW` does not care which produced
/// the orbitals it starts from, and saying so in the signature keeps that true.
pub struct QsGwMeanField<'a> {
    pub core_hamiltonian: &'a Array2<f64>,
    pub overlap: &'a Array2<f64>,
    /// Starting orbitals. Only the guess; the iteration replaces them.
    pub coefficients: &'a Array2<f64>,
    pub orbital_energies: &'a [f64],
    pub occupied_orbitals: usize,
    /// Floor on overlap eigenvalues for the Lowdin orthogonaliser.
    pub overlap_eigenvalue_floor: f64,
}

/// What a `qsGW` calculation produces.
#[derive(Clone, Debug)]
pub struct QsGwResult {
    /// The converged cycle, shaped like a one-shot result.
    pub g0w0: G0W0Result,
    /// The relaxed orbitals. These are the point of the method.
    pub coefficients: Array2<f64>,
    /// The relaxed eigenvalues of the effective Fock matrix.
    ///
    /// Not the same thing as [`G0W0Result::quasiparticle`]: these come from
    /// diagonalising `F`, the quasiparticle energies from solving the
    /// frequency-dependent equation on top. At convergence they agree closely
    /// but not exactly, and the gap between them measures how much the static
    /// approximation to `Sig_c` gave up.
    pub orbital_energies: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub history: Vec<EvGwIteration>,
    pub timings: EvGwTimings,
}

impl QsGwResult {
    pub fn name(&self) -> &'static str {
        "qsGW"
    }
}

/// Builds the integral engine for the current orbitals.
///
/// `qsGW` moves the orbitals every cycle, so this is called once per cycle
/// rather than once per calculation -- the difference in cost between `qsGW`
/// and `evGW`.
pub trait QsGwIntegralSource {
    /// A fresh integral engine for the given reference.
    fn integrals<'a>(
        &'a self,
        reference: &'a GwReference,
        windows: &GwOrbitalWindows,
    ) -> Result<Box<dyn GwIntegrals + 'a>>;

    /// The effective one-body matrix `H + J[P] - K[P]` for the current
    /// orbitals.
    ///
    /// `orbitals` and `occupied` are here for the density-fitted backend,
    /// whose exchange build contracts the occupied orbitals directly rather
    /// than the density; the four-centre backend ignores them.
    fn fock_matrix(
        &self,
        core_hamiltonian: &Array2<f64>,
        density: &Array2<f64>,
        orbitals: &Array2<f64>,
        occupied: usize,
    ) -> Result<Array2<f64>>;
}

/// Quasiparticle-self-consistent GW on a closed-shell reference.
///
/// # Errors
///
/// Fails on a malformed window, on a failed screening or Fock build. Not
/// converging is not an error: the result carries `converged = false` and the
/// history, as `evGW` does.
pub fn restricted_qsgw(
    source: &dyn QsGwIntegralSource,
    mean_field: &QsGwMeanField<'_>,
    windows: &GwOrbitalWindows,
    g0w0: &G0W0Options,
    options: &EvGwOptions,
) -> Result<QsGwResult> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let window = windows.green();
    let orbitals = mean_field.coefficients.ncols();
    ensure!(
        window.total_orbitals() == orbitals,
        "the orbital window covers {} orbitals but the reference has {orbitals}",
        window.total_orbitals()
    );
    ensure!(
        options.max_iterations > 0,
        "qsGW needs at least one cycle, got max_iterations = 0"
    );
    ensure!(
        !options.frozen_screening,
        "freezing W is an evGW0 option; qsGW rebuilds the orbitals every cycle, so there is no \
         fixed reference spectrum to freeze it at"
    );

    let linalg = LinAlg::new(Backend::Auto)?;
    let orthogonaliser =
        lowdin_orthogonalizer(mean_field.overlap, mean_field.overlap_eigenvalue_floor)?;

    let overall = Instant::now();
    let mut timings = EvGwTimings::default();
    let mut history = Vec::with_capacity(options.max_iterations);

    let mut coefficients = mean_field.coefficients.clone();
    let mut energies = mean_field.orbital_energies.to_vec();
    let occupied = mean_field.occupied_orbitals;

    let mut diis = Diis::new(options.diis_vectors.max(1));
    let mut converged = false;
    let mut last: Option<G0W0Result> = None;
    let mut iterations = 0usize;
    let mut scf_density = closed_shell_density(&coefficients, occupied);
    let mut previous_fock: Option<Array2<f64>> = None;
    ensure!(
        (0.0..1.0).contains(&options.damping),
        "the qsGW Fock damping must lie in [0, 1), got {}",
        options.damping
    );

    for iteration in 1..=options.max_iterations {
        iterations = iteration;
        let mut cycle = GwTimings::default();
        let cycle_start = Instant::now();

        // The reference is rebuilt from the *current* orbitals. This is the
        // whole difference from evGW: `is_kohn_sham` is false because the
        // effective Fock matrix carries exact exchange, not a functional, so
        // there is no `Sig_x - v_xc` correction to apply.
        let reference = GwReference::try_restricted(
            coefficients.clone(),
            energies.clone(),
            occupied,
            false,
            1.0,
        )?;

        let integrals = source.integrals(&reference, windows)?;

        let stage = Instant::now();
        let screening = direct_rpa_screening(
            integrals.as_ref(),
            &energies,
            windows.screening(),
            0,
            &g0w0.screening,
        )?;
        cycle.screening = stage.elapsed().as_secs_f64();

        let stage = Instant::now();
        let density =
            excitation_density_split(integrals.as_ref(), windows, &screening.x_plus_y, 0)?;
        cycle.excitation_density = stage.elapsed().as_secs_f64();

        let stage = Instant::now();
        let spectral = SpectralSelfEnergy::new(
            &energies,
            window,
            &screening.excitations,
            &density,
            g0w0.broadening,
        )?;
        let self_energy = spectral.diagonal()?;
        // The off-diagonal matrix is what makes this qsGW rather than evGW.
        let sigma = match options.qs_regularization {
            QsRegularization::Broadening => correlation_matrix(
                &energies,
                window,
                &screening.excitations,
                &density,
                g0w0.broadening,
                RESTRICTED_PREFACTOR,
            )?,
            QsRegularization::Srg { flow } => correlation_matrix_srg(
                &energies,
                window,
                &screening.excitations,
                &density,
                flow,
                RESTRICTED_PREFACTOR,
            )?,
        };
        cycle.self_energy = stage.elapsed().as_secs_f64();


        // The effective Fock matrix: exact exchange plus the static self-energy.
        let static_self_energy = embed_in_full_basis(&symmetrised(&sigma), window);
        let in_atomic_orbitals =
            molecular_to_atomic(&static_self_energy, &coefficients, mean_field.overlap);
        let mut fock =
            source.fock_matrix(
                mean_field.core_hamiltonian,
                &scf_density,
                &coefficients,
                occupied,
            )? + in_atomic_orbitals;

        // A commutator only tests occupied--virtual rotations. The GW
        // denominators and vertices also depend on diagonal and same-space
        // entries. Use the complete, *unmixed* residual, in hartree.
        let (residual, max_change) = fixed_point_residual(
            &fock, &coefficients, &energies, mean_field.overlap, &orthogonaliser,
        );
        ensure!(max_change.is_finite(), "non-finite qsGW fixed-point residual");

        cycle.total = cycle_start.elapsed().as_secs_f64();
        timings.screening += cycle.screening;
        timings.excitation_density += cycle.excitation_density;
        timings.self_energy += cycle.self_energy;
        timings.quasiparticle += cycle.quasiparticle;

        // The Fock eigenvalues, not the quasiparticle energies: they are what
        // the iteration actually moves, and what QuAcK's qsGW reports. The
        // quasiparticle solve does not feed back at all, so doing it every
        // cycle was 93% of the runtime for a number nothing read.
        let homo_global = occupied - 1;
        history.push(EvGwIteration {
            iteration,
            max_change,
            homo: energies[homo_global],
            lumo: energies[homo_global + 1],
            rpa_correlation_energy: screening.correlation_energy,
            satellites: 0,
        });
        history.last().expect("just pushed").print_progress(
            "qsGW",
            "max|C^T F C-e|",
            options.max_iterations,
            options.convergence,
            cycle_start.elapsed().as_secs_f64(),
        );

        // The quasiparticle equation is solved once, on the cycle that ends
        // the loop: its answer is the report, not an input to the iteration.
        let finished = max_change <= options.convergence || iteration == options.max_iterations;
        if finished {
            let stage = Instant::now();
            let quasiparticle = solve_quasiparticle_equation(
                &spectral,
                &no_static_shift(window.active_orbital_count()),
                &g0w0.quasiparticle,
            )?;
            cycle.quasiparticle = stage.elapsed().as_secs_f64();
            timings.quasiparticle += cycle.quasiparticle;

            converged = max_change <= options.convergence;
            last = Some(G0W0Result {
                excitation_densities: if g0w0.retain_excitation_densities {
                    Some(density)
                } else {
                    None
                },
                screening_window: *windows.screening(),
                quasiparticle,
                rpa_correlation_energy: screening.correlation_energy,
                galitskii_migdal_energy: self_energy.galitskii_migdal,
                self_energy,
                excitations: screening.excitations,
                window: window.clone(),
                timings: cycle,
            });
            break;
        }

        // Use the physical SCF commutator to give orbital relaxation
        // precedence over stiff virtual-level shifts at early iterates.
        // Include every fixed-point component in the DIIS norm as well,
        // so small errors in those levels continue to be resolved. The
        // factor 0.01 is a DIIS weight only. It keeps the occupied-virtual
        // response dominant while resolving small same-space updates.
        // Never scale the physical stopping criterion by this weight.
        let mut extrapolated = None;
        if options.diis_vectors > 1 {
            let fps = fock.dot(&scf_density).dot(mean_field.overlap);
            let commutator = &fps - &fps.t();
            diis.push(
                fock.iter().copied().collect(),
                commutator
                    .iter()
                    .copied()
                    .chain(residual.iter().map(|x| 0.01 * x))
                    .collect(),
            );
            extrapolated = diis.extrapolate_conditioned(0.0, 0.0, true);
        }
        match extrapolated {
            Some(values) => {
                for (target, value) in fock.iter_mut().zip(values) {
                    *target = value;
                }
            }
            None => {
                if options.damping > 0.0 {
                    if let Some(previous) = previous_fock.as_ref() {
                        fock = &fock * (1.0 - options.damping) + previous * options.damping;
                    }
                }
            }
        }
        previous_fock = Some(fock.clone());

        // Eigenvalues and eigenvectors come from the same matrix, together.
        let (updated_energies, updated_coefficients) =
            diag_in_orthonormal_basis_with_linalg(&linalg, &fock, &orthogonaliser, 0)?;
        energies = updated_energies.to_vec();
        coefficients = updated_coefficients;
        scf_density = closed_shell_density(&coefficients, occupied);
    }

    let result = last.expect("at least one cycle runs");
    timings.total = overall.elapsed().as_secs_f64();

    Ok(QsGwResult {
        g0w0: result,
        coefficients,
        orbital_energies: energies,
        iterations,
        converged,
        history,
        timings,
    })
}

/// Return the full restricted residual in a fixed orthonormal AO basis
/// (for DIIS), and its largest absolute canonical element (for stopping).
/// The orthogonal rotation U = X^T S C puts the signed residuals in
/// the same basis across DIIS iterations, even after an orbital phase
/// flip or a level crossing.
pub(super) fn fixed_point_residual(
    fock: &Array2<f64>,
    coefficients: &Array2<f64>,
    energies: &[f64],
    overlap: &Array2<f64>,
    x: &Array2<f64>,
) -> (Array2<f64>, f64) {
    let mut error = coefficients.t().dot(&fock.dot(coefficients));
    for (p, &e) in energies.iter().enumerate() {
        error[(p, p)] -= e;
    }
    let peak = error.iter().fold(0.0_f64, |m, v| {
        if v.is_finite() { m.max(v.abs()) } else { f64::INFINITY }
    });
    let u = x.t().dot(&overlap.dot(coefficients));
    (u.dot(&error).dot(&u.t()), peak)
}

/// `P = 2 C_occ C_occ^T`, the spin-summed closed-shell density.
fn closed_shell_density(coefficients: &Array2<f64>, occupied: usize) -> Array2<f64> {
    let occupied_block = coefficients.slice(ndarray::s![.., 0..occupied]);
    occupied_block.dot(&occupied_block.t()) * 2.0
}

/// Unused today; kept so the window type is in scope for the signature above.
#[allow(dead_code)]
fn window_orbitals(window: &OrbitalWindow) -> usize {
    window.total_orbitals()
}
