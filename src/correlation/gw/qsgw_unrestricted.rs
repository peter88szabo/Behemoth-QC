//! Quasiparticle-self-consistent GW on an open-shell reference.
//!
//! The closed-shell case and the physics notes are in [`super::qsgw`]. What
//! the open shell changes:
//!
//! ```text
//! Sig~(s)   = (Sig_c(s) + Sig_c(s)^T) / 2        per spin
//! Sig~AO(s) = S C(s) Sig~(s) C(s)^T S
//! F(s)      = H_core + J[P_a + P_b] - K[P(s)] + Sig~AO(s)
//! F(s) C(s) = S C(s) e(s)
//! P(s)      = C_occ(s) C_occ(s)^T
//! ```
//!
//! Four things are worth stating because each of them is a way to get this
//! wrong:
//!
//! * **One screening, two self-energies.** `W` comes from the spin-conserved
//!   particle-hole manifold spanning both channels, so there is a single set
//!   of excitations; `G` is diagonal in spin, so each channel gets its own
//!   `Sig_c` from its own `rho(s)`.
//! * **The self-energy prefactor is one, not two.** The closed-shell form
//!   carries a factor two for the spin sum that an explicit spin channel has
//!   already done. This is QuAcK's `UGW_self_energy` convention and matches
//!   the diagonal open-shell self-energy already in this module.
//! * **The density carries no factor two.** `P(s) = C_occ C_occ^T`, one spin's
//!   worth. The Hartree term then sums both, the exchange term does not --
//!   Pople-Nesbet, which is what
//!   [`build_open_shell_focks_with_exact_exchange_fraction`] builds.
//! * **DIIS is per spin, with separate subspaces.** The two channels are
//!   coupled through `W`, but their Fock matrices are different objects with
//!   different error vectors; a shared subspace would average the two.
//!   Convergence, by contrast, is measured over both at once, because one
//!   channel settling says nothing about the other.

use std::time::Instant;

use anyhow::{ensure, Result};
use ndarray::Array2;

use crate::hamiltonian::hartree_fock::build_open_shell_focks_with_exact_exchange_fraction;
use crate::lowdin_gendiag::{diag_in_orthonormal_basis_with_linalg, lowdin_orthogonalizer};
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::solver::diis::Diis;

use super::evgw::{EvGwIteration, EvGwOptions, EvGwTimings};
use super::excitation_density_unrestricted::unrestricted_excitation_density_split;
use super::g0w0::G0W0Options;
use super::g0w0_unrestricted::UnrestrictedG0W0Result;
use super::gw_timings::GwTimings;
use super::integrals::GwIntegrals;
use super::integrals_four_centre::FourCentreGwIntegrals;
use super::integrals_ri::FittedGwIntegrals;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::numeric::memory::default_max_memory_mb;
use super::orbital_windows::GwOrbitalWindows;
use super::quasiparticle::{no_static_shift, solve_quasiparticle_equation};
use super::reference::GwReference;
use super::screening_unrestricted::unrestricted_direct_rpa_screening;
use super::self_energy_matrix::{
    correlation_matrix, correlation_matrix_srg, embed_in_full_basis, molecular_to_atomic, symmetrised,
    QsRegularization,
};
use super::self_energy_unrestricted::UnrestrictedSpectralSelfEnergy;

/// One spin channel's self-energy prefactor: the spin sum is already explicit.
const UNRESTRICTED_PREFACTOR: f64 = 1.0;

/// Which integrals the open-shell iteration runs on.
///
/// `qsGW` rebuilds the molecular-orbital integrals every cycle because the
/// orbitals move, so this choice matters far more here than for `evGW`:
/// density fitting replaces a four-index transform per cycle with a
/// three-index one.
pub enum UnrestrictedQsGwIntegrals<'a> {
    /// Exact four-centre, used for both the transform and the Fock rebuild.
    Exact(&'a PackedAoEri),
    /// Density-fitted, likewise for both.
    Fitted(&'a InCoreRiJk),
}

impl UnrestrictedQsGwIntegrals<'_> {
    /// The two spin-resolved effective Fock matrices,
    /// `H + J[P_a + P_b] - K[P_s]` -- Pople-Nesbet with exact exchange.
    pub(super) fn focks(
        &self,
        core_hamiltonian: &Array2<f64>,
        densities: &[Array2<f64>; 2],
        coefficients: &[Array2<f64>; 2],
        occupied: [usize; 2],
    ) -> Result<[Array2<f64>; 2]> {
        match self {
            Self::Exact(ao_eris) => {
                let (alpha, beta) = build_open_shell_focks_with_exact_exchange_fraction(
                    core_hamiltonian,
                    &densities[0],
                    &densities[1],
                    ao_eris,
                    1.0,
                )?;
                Ok([alpha, beta])
            }
            Self::Fitted(provider) => {
                // The Hartree term sees both spins, the exchange term only its
                // own: one fitted build per channel, and the Coulomb halves
                // summed. `RiJkBuild::exchange` is the bare
                // `sum_i (mu i|nu i)`, which for a single spin channel is
                // already `K[P_s]`.
                let mut coulomb = Array2::<f64>::zeros(core_hamiltonian.raw_dim());
                let mut exchange = Vec::with_capacity(2);
                for spin in 0..2 {
                    let columns: Vec<usize> = (0..occupied[spin]).collect();
                    let fitted =
                        provider.build(&densities[spin], &coefficients[spin], &columns)?;
                    coulomb = coulomb + &fitted.coulomb;
                    exchange.push(fitted.exchange);
                }
                let beta = exchange.pop().expect("two channels");
                let alpha = exchange.pop().expect("two channels");
                Ok([
                    core_hamiltonian + &coulomb - &alpha,
                    core_hamiltonian + &coulomb - &beta,
                ])
            }
        }
    }

    /// The molecular-orbital integrals for the current orbitals.
    pub(super) fn transform<'b>(
        &'b self,
        reference: &'b GwReference,
        split: &[GwOrbitalWindows; 2],
    ) -> Result<Box<dyn GwIntegrals + 'b>> {
        Ok(match self {
            Self::Exact(ao_eris) => Box::new(FourCentreGwIntegrals::with_split_windows(
                ao_eris,
                reference,
                split.clone(),
            )?),
            Self::Fitted(provider) => Box::new(FittedGwIntegrals::with_split_windows(
                provider,
                reference,
                split.clone(),
                default_max_memory_mb(),
            )?),
        })
    }
}

/// Everything open-shell `qsGW` needs from the converged mean field.
pub struct UnrestrictedQsGwMeanField<'a> {
    pub core_hamiltonian: &'a Array2<f64>,
    pub overlap: &'a Array2<f64>,
    /// Starting orbitals per spin. Only the guess; the iteration replaces them.
    pub coefficients: [&'a Array2<f64>; 2],
    pub orbital_energies: [&'a [f64]; 2],
    pub occupied: [usize; 2],
    pub overlap_eigenvalue_floor: f64,
}

/// What an open-shell `qsGW` calculation produces.
#[derive(Clone, Debug)]
pub struct UnrestrictedQsGwResult {
    /// The converged cycle, shaped like a one-shot open-shell result.
    pub g0w0: UnrestrictedG0W0Result,
    /// The relaxed orbitals per spin. These are the point of the method.
    pub coefficients: [Array2<f64>; 2],
    /// The relaxed eigenvalues of the effective Fock matrices.
    pub orbital_energies: [Vec<f64>; 2],
    pub iterations: usize,
    pub converged: bool,
    pub history: Vec<EvGwIteration>,
    pub timings: EvGwTimings,
}

impl UnrestrictedQsGwResult {
    pub fn name(&self) -> &'static str {
        "qsGW"
    }
}

/// Quasiparticle-self-consistent GW on an unrestricted reference.
///
/// The same integrals serve the molecular-orbital transform and the Fock
/// rebuild, so both follow [`UnrestrictedQsGwIntegrals`].
pub fn unrestricted_qsgw(
    integrals: &UnrestrictedQsGwIntegrals<'_>,
    mean_field: &UnrestrictedQsGwMeanField<'_>,
    split: &[GwOrbitalWindows; 2],
    g0w0: &G0W0Options,
    options: &EvGwOptions,
) -> Result<UnrestrictedQsGwResult> {
    let _clock = crate::correlation::gw::clock::GwClock::start();
    let windows = [*split[0].green(), *split[1].green()];
    let screening_windows = [*split[0].screening(), *split[1].screening()];
    let orbitals = mean_field.coefficients[0].ncols();
    for spin in 0..2 {
        ensure!(
            windows[spin].total_orbitals() == orbitals,
            "the spin-{spin} orbital window covers {} orbitals but the reference has {orbitals}",
            windows[spin].total_orbitals()
        );
    }
    ensure!(
        options.max_iterations > 0,
        "qsGW needs at least one cycle, got max_iterations = 0"
    );
    ensure!(
        !options.frozen_screening,
        "freezing W is an evGW0 option; qsGW rebuilds the orbitals every cycle, so there is no \
         fixed reference spectrum to freeze it at"
    );
    ensure!(
        (0.0..1.0).contains(&options.damping),
        "the qsGW Fock damping must lie in [0, 1), got {}",
        options.damping
    );

    let linalg = LinAlg::new(Backend::Auto)?;
    let orthogonaliser =
        lowdin_orthogonalizer(mean_field.overlap, mean_field.overlap_eigenvalue_floor)?;

    let overall = Instant::now();
    let mut timings = EvGwTimings::default();
    let mut history = Vec::with_capacity(options.max_iterations);

    let mut coefficients = [
        mean_field.coefficients[0].clone(),
        mean_field.coefficients[1].clone(),
    ];
    let mut energies = [
        mean_field.orbital_energies[0].to_vec(),
        mean_field.orbital_energies[1].to_vec(),
    ];
    let occupied = mean_field.occupied;
    // One spin's worth: the Hartree term sums both, the exchange term does not.
    let mut densities = [
        spin_density(&coefficients[0], occupied[0]),
        spin_density(&coefficients[1], occupied[1]),
    ];

    // Separate subspaces: the two Fock matrices are different objects.
    let mut diis = [
        Diis::new(options.diis_vectors.max(1)),
        Diis::new(options.diis_vectors.max(1)),
    ];
    let mut previous_fock: [Option<Array2<f64>>; 2] = [None, None];
    let mut converged = false;
    let mut last: Option<UnrestrictedG0W0Result> = None;
    let mut iterations = 0usize;

    for iteration in 1..=options.max_iterations {
        iterations = iteration;
        let mut cycle = GwTimings::default();
        let cycle_start = Instant::now();

        // Rebuilt from the current orbitals; the effective Fock matrix carries
        // exact exchange, so there is no `Sig_x - v_xc` correction.
        let reference = GwReference::try_unrestricted(
            [coefficients[0].clone(), coefficients[1].clone()],
            [energies[0].clone(), energies[1].clone()],
            occupied,
            false,
            1.0,
        )?;
        let built = integrals.transform(&reference, split)?;

        let stage = Instant::now();
        let screening = unrestricted_direct_rpa_screening(
            built.as_ref(),
            &reference.orbital_energies,
            &screening_windows,
            &g0w0.screening,
        )?;
        cycle.screening = stage.elapsed().as_secs_f64();

        let stage = Instant::now();
        let spin_densities = unrestricted_excitation_density_split(
            built.as_ref(),
            split,
            &screening.x_plus_y,
            screening.alpha_pairs,
        )?;
        cycle.excitation_density = stage.elapsed().as_secs_f64();

        // Two self-energies: G is diagonal in spin.
        let stage = Instant::now();
        let mut static_self_energies = Vec::with_capacity(2);
        for spin in 0..2 {
            static_self_energies.push(spin_static_potential(
                &energies[spin], &windows[spin], &screening.excitations,
                &spin_densities[spin], g0w0, options,
            )?);
        }
        cycle.self_energy = stage.elapsed().as_secs_f64();

        // Pople-Nesbet with the static self-energy added per channel.
        let mut focks = integrals.focks(
            mean_field.core_hamiltonian,
            &densities,
            &coefficients,
            occupied,
        )?;
        for spin in 0..2 {
            focks[spin] = &focks[spin]
                + &molecular_to_atomic(
                    &static_self_energies[spin],
                    &coefficients[spin],
                    mean_field.overlap,
                );
        }

        // One residual over both channels: they are one fixed-point problem.
        let mut max_change = 0.0f64;
        let mut commutators = Vec::with_capacity(2);
        for spin in 0..2 {
            let fps = focks[spin].dot(&densities[spin]).dot(mean_field.overlap);
            let spf = mean_field.overlap.dot(&densities[spin]).dot(&focks[spin]);
            let commutator = fps - spf;
            max_change = max_change.max(
                commutator
                    .iter()
                    .fold(0.0f64, |worst, value| worst.max(value.abs())),
            );
            commutators.push(commutator);
        }

        cycle.total = cycle_start.elapsed().as_secs_f64();
        timings.screening += cycle.screening;
        timings.excitation_density += cycle.excitation_density;
        timings.self_energy += cycle.self_energy;

        let (homo, lumo) = frontier(&energies, occupied);
        history.push(EvGwIteration {
            iteration,
            max_change,
            homo,
            lumo,
            rpa_correlation_energy: screening.correlation_energy,
            satellites: 0,
        });
        history.last().expect("just pushed").print_progress(
            "qsGW (unrestricted)",
            "max|FPS-SPF|",
            options.max_iterations,
            options.convergence,
            cycle_start.elapsed().as_secs_f64(),
        );

        let finished = max_change <= options.convergence || iteration == options.max_iterations;
        if finished {
            // The quasiparticle equation is solved once, on the cycle that
            // ends the loop: its answer is the report, not an input.
            let stage = Instant::now();
            let mut quasiparticle = Vec::with_capacity(2);
            let mut diagonals = Vec::with_capacity(2);
            let mut galitskii_migdal = 0.0;
            for spin in 0..2 {
                let spectral = UnrestrictedSpectralSelfEnergy::new(
                    spin,
                    &energies[spin],
                    &windows[spin],
                    &screening.excitations,
                    &spin_densities[spin],
                    g0w0.broadening,
                )?;
                let diagonal = spectral.diagonal()?;
                galitskii_migdal += diagonal.galitskii_migdal;
                quasiparticle.push(solve_quasiparticle_equation(
                    &spectral,
                    &no_static_shift(windows[spin].active_orbital_count()),
                    &g0w0.quasiparticle,
                )?);
                diagonals.push(diagonal);
            }
            cycle.quasiparticle = stage.elapsed().as_secs_f64();
            timings.quasiparticle += cycle.quasiparticle;

            let [beta_qp, alpha_qp] = [
                quasiparticle.pop().expect("two channels"),
                quasiparticle.pop().expect("two channels"),
            ];
            let [beta_sigma, alpha_sigma] = [
                diagonals.pop().expect("two channels"),
                diagonals.pop().expect("two channels"),
            ];

            converged = max_change <= options.convergence;
            last = Some(UnrestrictedG0W0Result {
                screening_windows,
                excitation_densities: if g0w0.retain_excitation_densities {
                    Some(spin_densities)
                } else {
                    None
                },
                quasiparticle: [alpha_qp, beta_qp],
                rpa_correlation_energy: screening.correlation_energy,
                galitskii_migdal_energy: galitskii_migdal,
                self_energy: [alpha_sigma, beta_sigma],
                excitations: screening.excitations,
                windows,
                timings: cycle,
            });
            break;
        }

        for spin in 0..2 {
            // Raw matrices into DIIS; damping only while it has no subspace.
            // Mixing the two breaks the extrapolation's premise -- see the
            // closed-shell driver, where doing it wrong cost a factor of four
            // in cycles.
            let mut extrapolated = None;
            if options.diis_vectors > 1 {
                diis[spin].push(
                    focks[spin].iter().copied().collect(),
                    commutators[spin].iter().copied().collect(),
                );
                extrapolated = diis[spin].extrapolate();
            }
            match extrapolated {
                Some(values) => {
                    for (target, value) in focks[spin].iter_mut().zip(values) {
                        *target = value;
                    }
                }
                None => {
                    if options.damping > 0.0 {
                        if let Some(previous) = previous_fock[spin].as_ref() {
                            focks[spin] = &focks[spin] * (1.0 - options.damping)
                                + previous * options.damping;
                        }
                    }
                }
            }
            previous_fock[spin] = Some(focks[spin].clone());

            let (updated_energies, updated_coefficients) = diag_in_orthonormal_basis_with_linalg(
                &linalg,
                &focks[spin],
                &orthogonaliser,
                0,
            )?;
            energies[spin] = updated_energies.to_vec();
            coefficients[spin] = updated_coefficients;
            densities[spin] = spin_density(&coefficients[spin], occupied[spin]);
        }
    }

    let result = last.expect("at least one cycle runs");
    timings.total = overall.elapsed().as_secs_f64();

    Ok(UnrestrictedQsGwResult {
        g0w0: result,
        coefficients,
        orbital_energies: energies,
        iterations,
        converged,
        history,
        timings,
    })
}

/// `P(s) = C_occ C_occ^T`, one spin channel's density.
pub(super) fn spin_density(coefficients: &Array2<f64>, occupied: usize) -> Array2<f64> {
    let block = coefficients.slice(ndarray::s![.., 0..occupied]);
    block.dot(&block.t())
}

/// Hermitian on-shell correlation potential in the full MO frame, in
/// hartree. Both unrestricted and common-orbital qsGW have spin-resolved
/// propagators and the same RPA spin sum. Frozen rows and columns are zero.
pub(super) fn spin_static_potential(
    energies: &[f64],
    window: &super::OrbitalWindow,
    poles: &[f64],
    density: &ndarray::Array3<f64>,
    g0w0: &G0W0Options,
    options: &EvGwOptions,
) -> Result<Array2<f64>> {
    let sigma = match options.qs_regularization {
        QsRegularization::Broadening => correlation_matrix(
            energies, window, poles, density, g0w0.broadening, UNRESTRICTED_PREFACTOR,
        )?,
        QsRegularization::Srg { flow } => correlation_matrix_srg(
            energies, window, poles, density, flow, UNRESTRICTED_PREFACTOR,
        )?,
    };
    Ok(embed_in_full_basis(&symmetrised(&sigma), window))
}

/// Highest occupied and lowest virtual across both channels, which for an open
/// shell need not lie in the same one.
fn frontier(energies: &[Vec<f64>; 2], occupied: [usize; 2]) -> (f64, f64) {
    let mut homo = f64::NEG_INFINITY;
    let mut lumo = f64::INFINITY;
    for spin in 0..2 {
        if occupied[spin] > 0 {
            homo = homo.max(energies[spin][occupied[spin] - 1]);
        }
        if occupied[spin] < energies[spin].len() {
            lumo = lumo.min(energies[spin][occupied[spin]]);
        }
    }
    (homo, lumo)
}
