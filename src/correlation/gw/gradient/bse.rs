//! Analytic gradient of a static BSE@G0W0 excitation energy.
//!
//! # The derivative at fixed amplitudes
//!
//! With `u = (X; Y)` normalised as `X^T X - Y^T Y = 1` (TDA: `Y = 0`), the
//! excitation energy is stationary in the amplitudes, so
//!
//! ```text
//! dOm = sum (X X^T + Y Y^T)_{ia,jb} dA_{ia,jb} + sum (X Y^T + Y X^T)_{ia,jb} dB_{ia,jb}
//! ```
//!
//! and with Behemoth's matrices
//!
//! ```text
//! A = (E_a - E_i) delta + c (ia|jb) - (ij|ab) + 4 sum_m rho_ij rho_ab w_m
//! B =                     c (ia|jb) - (ib|ja) + 4 sum_m rho_ib rho_aj w_m
//! ```
//!
//! the adjoint splits into: weights on the quasiparticle energies, which seed
//! the G0W0 reverse pass; direct `(ia|jb)` and `(ij|ab)` adjoints; and the
//! static-kernel term, which reaches the RPA eigenproblem and the `(pq|jb)`
//! vertex through `(K + eta^2)^{-1}`.

#[path = "tracking.rs"]
mod tracking;

use anyhow::{anyhow, bail, ensure, Result};
use ndarray::{Array2, Array4};

use crate::correlation::bse::{
    bse_coupling_matrix, bse_tda_matrix, solve_bse_tda, solve_linear_response,
    static_screened_kernel, BseOptions, BseSpin,
};
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::molecule::Molecule;

use super::super::evgw::EvGwOptions;
use super::super::g0w0::G0W0Options;
use super::super::integrals::GwIntegrals;
use super::super::orbital_windows::GwOrbitalWindows;
use super::super::reference::GwReference;
use super::super::restricted_driver::{reference_from_restricted_hartree_fock, windows_for};
use super::driver::{assemble_window_adjoint, GwIntegralSource};
use super::evgw::gw_forward;
use super::factorised::{ri_reverse_factors, MoFactors};
use super::initial_screen::InitialScreen;
use super::orbital_response::{rhf_relaxed_gradient, MolecularOrbitalAdjoint, RelaxedGradient};
use super::spectral_adjoint::{SpectralG0W0Adjoint, SpectralG0W0Forward, StaticKernelSeed};
use super::GwGradientOptions;

/// Excitation energies closer than this (hartree) make a state degenerate,
/// and a single degenerate root has no derivative.
const DEGENERATE_STATE_TOLERANCE: f64 = 1.0e-7;

/// The forward BSE quantities the reverse pass reads.
#[derive(Clone, Debug)]
pub(crate) struct BseForward {
    pub gw: SpectralG0W0Forward,
    initial: Option<InitialScreen>,
    /// Excitation energies, ascending.
    pub excitations: Vec<f64>,
    /// `X`, one row per state.
    pub x: Array2<f64>,
    /// `Y`, one row per state; `None` in the Tamm-Dancoff approximation.
    pub y: Option<Array2<f64>>,
    pub spin: BseSpin,
    pub kernel_broadening: f64,
}

/// Settings of the BSE forward model.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BseModel<'a> {
    /// `Sig_x - v_xc` per Green's-function orbital, and the reference's
    /// exact-exchange fraction when it is Kohn-Sham.
    pub static_shift: &'a [f64],
    pub kohn_sham_exchange: Option<f64>,
    /// Screening, broadening and quasiparticle solver of the GW step.
    pub g0w0: &'a G0W0Options,
    /// `Some` for BSE@evGW (or evGW0).
    pub self_consistency: Option<&'a EvGwOptions>,
    /// Both cBSE channels couple the PBE correlation block to KS screening.
    pub local: Option<&'a Array2<f64>>,
    pub tamm_dancoff: bool,
    pub spin: BseSpin,
    pub kernel_broadening: f64,
    /// Frontier scissor of the GW step (solved absolute MO range).
    pub scissor: Option<&'a std::ops::Range<usize>>,
}

/// Runs G0W0 and the static BSE and keeps what the gradient needs.
pub(crate) fn bse_forward(
    integrals: &dyn GwIntegrals,
    reference: &GwReference,
    windows: &GwOrbitalWindows,
    model: BseModel<'_>,
) -> Result<BseForward> {
    let green = windows.green();
    let screening = windows.screening();
    ensure!(
        screening.active_orbitals().start >= green.active_orbitals().start
            && screening.active_orbitals().end <= green.active_orbitals().end,
        "the screening window must lie inside the Green's-function window"
    );
    let gw = gw_forward(
        integrals,
        reference,
        windows,
        model.static_shift,
        model.kohn_sham_exchange,
        model.g0w0,
        model.self_consistency,
        model.scissor,
    )?;
    let offset = screening.active_orbitals().start - green.active_orbitals().start;
    let count = screening.active_orbital_count();
    let density = gw.density.slice(ndarray::s![
        offset..offset + count,
        offset..offset + count,
        ..
    ]);
    let initial = (model.local.is_some()
        && model
            .self_consistency
            .is_some_and(|ev| !ev.frozen_screening))
    .then(|| InitialScreen::from_scf(&gw, model.kernel_broadening))
    .transpose()?;
    let kernel = match &initial {
        Some(w) => w.resonant(&gw),
        None => static_screened_kernel(
            &density,
            &gw.excitations,
            screening,
            model.kernel_broadening,
        )?,
    };
    let quasiparticle = gw.energies()[offset..offset + count].to_vec();
    let mut a = bse_tda_matrix(integrals, &quasiparticle, screening, &kernel, model.spin)?;
    drop(kernel);
    if let Some(f) = model.local {
        a += f;
    }
    let (excitations, x, y) = if model.tamm_dancoff {
        let solution = solve_bse_tda(&a, model.spin)?;
        (solution.excitations, solution.amplitudes, None)
    } else {
        let mut b = match &initial {
            Some(w) => w.coupling(&gw, model.spin),
            None => bse_coupling_matrix(
                integrals,
                screening,
                &density,
                &gw.excitations,
                model.kernel_broadening,
                model.spin,
            )?,
        };
        if let Some(f) = model.local {
            b += f;
        }
        let solution = solve_linear_response(&a, &b)?;
        let x = (&solution.x_plus_y + &solution.x_minus_y) * 0.5;
        let y = (&solution.x_plus_y - &solution.x_minus_y) * 0.5;
        (solution.excitations, x, Some(y))
    };
    Ok(BseForward {
        gw,
        initial,
        excitations,
        x,
        y,
        spin: model.spin,
        kernel_broadening: model.kernel_broadening,
    })
}

impl BseForward {
    /// Largest resonant contribution on the actual differentiation
    /// branch. MO indices are absolute and zero based. Normalize by
    /// X^T X so the diagnostic also applies to a full BSE eigenvector
    /// whose signed metric norm is X^T X - Y^T Y = 1.
    pub(super) fn leading_configuration(&self, state: usize) -> Result<(usize, usize, f64)> {
        let w = self.gw.windows.screening();
        let x = self.x.row(state);
        let (k, square) = x
            .iter()
            .enumerate()
            .map(|(i, v)| (i, v * v))
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .ok_or_else(|| anyhow!("empty BSE excitation vector"))?;
        let n = w.active_virtual_count();
        Ok((
            w.active_occupied().start + k / n,
            w.active_virtual().start + k % n,
            square / x.dot(&x),
        ))
    }

    /// Adjoints of `Om_state`: the G0W0 primitives plus the `(ij|ab)` block.
    pub(crate) fn adjoint(&self, state: usize) -> Result<(SpectralG0W0Adjoint, Array4<f64>)> {
        ensure!(
            state < self.excitations.len(),
            "BSE state {state} requested but only {} exist",
            self.excitations.len()
        );
        for neighbour in [state.wrapping_sub(1), state + 1] {
            if let Some(other) = self.excitations.get(neighbour) {
                if (other - self.excitations[state]).abs() < DEGENERATE_STATE_TOLERANCE {
                    bail!(
                        "BSE state {state} is degenerate with state {neighbour} ({:.3e} Eh apart); \
                         one root of a degenerate pair has no gradient",
                        (other - self.excitations[state]).abs()
                    );
                }
            }
        }
        let windows = &self.gw.windows;
        let screening = windows.screening();
        let green = windows.green();
        let occupied = screening.active_occupied_count();
        let virtuals = screening.active_virtual_count();
        let offset = screening.active_orbitals().start - green.active_orbitals().start;
        let pairs = occupied * virtuals;
        let x = self.x.row(state);
        let zero = ndarray::Array1::<f64>::zeros(pairs);
        let y = self.y.as_ref().map_or(zero.view(), |y| y.row(state));
        let coulomb = match self.spin {
            BseSpin::Singlet => 2.0,
            BseSpin::Triplet => 0.0,
        };

        let mut seed = vec![0.0; green.active_orbital_count()];
        let mut coulomb_bar = Array4::<f64>::zeros((occupied, virtuals, occupied, virtuals));
        let mut exchange_bar = Array4::<f64>::zeros((occupied, occupied, virtuals, virtuals));
        // The screened A seed is also the negative of the bare exchange
        // seed. Reuse its buffer until the screening reverse pass returns.
        let mut coupling = self
            .y
            .as_ref()
            .map(|_| Array2::<f64>::zeros((pairs, pairs)));
        for i in 0..occupied {
            for a in 0..virtuals {
                let ia = i * virtuals + a;
                for j in 0..occupied {
                    for b in 0..virtuals {
                        let jb = j * virtuals + b;
                        let abar = x[ia] * x[jb] + y[ia] * y[jb];
                        let bbar = x[ia] * y[jb] + y[ia] * x[jb];
                        coulomb_bar[(i, a, j, b)] += coulomb * (abar + bbar);
                        coulomb_bar[(i, b, j, a)] -= bbar;
                        exchange_bar[(i, j, a, b)] = abar;
                        if let Some(ref mut c) = coupling {
                            c[(i * virtuals + b, a * occupied + j)] = bbar;
                        }
                    }
                }
                let diagonal = x[ia] * x[ia] + y[ia] * y[ia];
                seed[offset + i] -= diagonal;
                seed[offset + occupied + a] += diagonal;
            }
        }
        // A cBSE kernel built on the original KS gaps contributes via
        // its own inverse. The quasiparticle adjoint remains on evGW.
        let kernel = StaticKernelSeed {
            resonant: exchange_bar
                .view()
                .into_shape((occupied * occupied, virtuals * virtuals))?,
            coupling,
            broadening: self.kernel_broadening,
        };
        let mut adjoint = self
            .gw
            .full_adjoint(&seed, self.initial.is_none().then_some(&kernel))?;
        if let Some(w) = &self.initial {
            w.add_adjoint(&self.gw, &kernel, &mut adjoint);
        }
        exchange_bar.mapv_inplace(|x| -x);
        adjoint.coulomb += &coulomb_bar;
        Ok((adjoint, exchange_bar))
    }

    /// Collapse the root sensitivity to MO integrals. After the last
    /// spectral contraction, keep only the window definitions and exchange
    /// fraction. No RPA eigenvectors, pole densities or BSE amplitudes are
    /// needed for the fitting derivative or subsequent CP-HF/KS solve.
    pub(crate) fn molecular_orbital_adjoint<'a>(
        self,
        state: usize,
        integrals: GwIntegralSource<'a>,
        forward_factors: Option<MoFactors>,
        coefficients: &Array2<f64>,
        max_memory_mb: usize,
    ) -> Result<MolecularOrbitalAdjoint<'a>> {
        let (adjoint, exchange_bar) = self.adjoint(state)?;
        let windows = self.gw.windows.clone();
        let exact_exchange = self.gw.kohn_sham_exchange;
        drop(self);
        let factors = match integrals {
            GwIntegralSource::Ri(provider) => {
                Some(ri_reverse_factors(provider, coefficients, max_memory_mb)?)
            }
            GwIntegralSource::Cholesky(_) => forward_factors.map(|f| (f.raw, f.fitted)),
            GwIntegralSource::Exact => None,
        };
        let (raw, fitted) = factors.unzip();
        assemble_window_adjoint(
            &windows,
            exact_exchange,
            &adjoint,
            Some(&exchange_bar),
            integrals,
            fitted.as_ref().zip(raw),
        )
    }
}

/// Which BSE state a gradient differentiates.
pub enum BseStateSelection<'s> {
    /// A fixed root of the channel, 0 = lowest.
    Index(usize),
    /// The state with the largest transition-density overlap with the one
    /// followed at the previous geometry (root following).
    Follow(&'s mut BseRootFollower),
}

impl From<usize> for BseStateSelection<'_> {
    fn from(state: usize) -> Self {
        BseStateSelection::Index(state)
    }
}

impl<'s> From<&'s mut BseRootFollower> for BseStateSelection<'s> {
    fn from(follower: &'s mut BseRootFollower) -> Self {
        BseStateSelection::Follow(follower)
    }
}

/// Root following across geometries by transition-density overlap.
///
/// The followed state is stored as its AO transition density
/// `T = C_occ X C_vir^T`. At a new geometry every root `n` gets the overlap
/// `o_n = tr(T_old^T S T_n S)` with the current AO overlap `S`, and the root
/// with the largest `|o_n|` is followed. The first geometry takes `initial`.
#[derive(Clone, Debug)]
pub struct BseRootFollower {
    initial: usize,
    previous: Option<Array2<f64>>,
    frames: Option<Box<tracking::Frames>>,
    /// What the last selection did.
    pub last: Option<BseFollowStep>,
}

/// One root-following decision.
#[derive(Clone, Copy, Debug)]
pub struct BseFollowStep {
    /// The chosen root, 0 = lowest.
    pub state: usize,
    /// `|o_n|` of the chosen root (1 at the first geometry).
    pub overlap: f64,
    /// The root index followed at the previous geometry, when it differs.
    pub switched_from: Option<usize>,
}

impl BseRootFollower {
    /// Starts at root `initial` (0 = lowest).
    pub fn new(initial: usize) -> Self {
        Self {
            initial,
            previous: None,
            frames: None,
            last: None,
        }
    }

    /// Follow the resonant AO transition density on the supplied orbital
    /// basis. qsGW changes this basis even at a fixed nuclear geometry.
    fn select(
        &mut self,
        amplitudes: &Array2<f64>,
        screening: &super::super::orbital_window::OrbitalWindow,
        coefficients: &Array2<f64>,
        overlap: &Array2<f64>,
    ) -> Result<usize> {
        let states = amplitudes.nrows();
        let (state, value) = match &self.previous {
            None => {
                ensure!(
                    self.initial < states,
                    "BSE root {} requested but the channel has only {states} roots",
                    self.initial + 1
                );
                (self.initial, 1.0)
            }
            Some(previous) => {
                let metric = overlap.dot(previous).dot(overlap);
                // Contract C_occ^T S T_old S C_vir once, then take
                // its overlap with each X. This is the same trace as
                // building an AO density for each candidate root, at
                // much lower cost in an Opt Freq sequence.
                // Both the reference and the current state use AO densities.
                let occ = coefficients.slice(ndarray::s![.., screening.active_occupied()]);
                let vir = coefficients.slice(ndarray::s![.., screening.active_virtual()]);
                let projected = occ.t().dot(&metric).dot(&vir);
                let projection = ndarray::Array1::from_iter(projected.iter().copied());
                let mut best = (0, -1.0);
                for state in 0..states {
                    let value = amplitudes.row(state).dot(&projection).abs();
                    if value > best.1 {
                        best = (state, value);
                    }
                }
                best
            }
        };
        let previous_state = self.last.map(|step| step.state);
        self.previous = Some(transition_density(
            amplitudes,
            screening,
            coefficients,
            state,
        )?);
        self.last = Some(BseFollowStep {
            state,
            overlap: value,
            switched_from: previous_state.filter(|old| *old != state),
        });
        Ok(state)
    }
}

/// `T = C_occ X C_vir^T` of one state over the screening window.
fn transition_density(
    amplitudes: &Array2<f64>,
    screening: &super::super::orbital_window::OrbitalWindow,
    coefficients: &Array2<f64>,
    state: usize,
) -> Result<Array2<f64>> {
    let occupied = screening.active_occupied();
    let virtuals = screening.active_virtual();
    let x = amplitudes
        .row(state)
        .to_owned()
        .into_shape((occupied.len(), virtuals.len()))
        .map_err(|error| anyhow!("BSE amplitude reshape: {error}"))?;
    let c_occ = coefficients.slice(ndarray::s![.., occupied]);
    let c_vir = coefficients.slice(ndarray::s![.., virtuals]);
    Ok(c_occ.dot(&x).dot(&c_vir.t()))
}

/// Resolves a selection against a solved BSE problem.
pub(crate) fn select_state(
    forward: &BseForward,
    coefficients: &Array2<f64>,
    overlap: &Array2<f64>,
    mut selection: BseStateSelection<'_>,
) -> Result<usize> {
    if let BseStateSelection::Follow(ref mut f) = selection {
        if f.frames.is_some() {
            return f.select_geometry(forward, coefficients);
        }
    }
    select_amplitudes(
        &forward.x,
        forward.gw.windows.screening(),
        coefficients,
        overlap,
        selection,
    )
}

/// Select a zero-based root using its own amplitudes, orbitals and window.
/// This is shared by the quasiparticle and static effective-Fock models.
pub(super) fn select_amplitudes(
    x: &Array2<f64>,
    screening: &super::super::orbital_window::OrbitalWindow,
    coefficients: &Array2<f64>,
    overlap: &Array2<f64>,
    selection: BseStateSelection<'_>,
) -> Result<usize> {
    match selection {
        BseStateSelection::Index(state) => Ok(state),
        BseStateSelection::Follow(follower) => follower.select(x, screening, coefficients, overlap),
    }
}

/// Gradient of one static BSE@G0W0@RHF excitation energy.
#[derive(Clone, Debug)]
pub struct BseGradientResult {
    /// The differentiated root, 0 = lowest.
    pub state: usize,
    /// Absolute occupied and virtual MO indices (zero based) and
    /// fraction of the squared resonant norm of the selected root.
    pub leading_configuration: (usize, usize, f64),
    /// Every excitation energy of the requested channel, hartree.
    pub excitation_energies: Vec<f64>,
    /// The differentiated one.
    pub excitation_energy: f64,
    /// `dOm/dR`, hartree per bohr.
    pub gradient: Vec<[f64; 3]>,
    pub relaxation: RelaxedGradient,
}

/// Analytic nuclear gradient of BSE@G0W0@RHF (or BSE@evGW with
/// `options.self_consistency`) excitation `state` (0 = lowest)
/// of channel `spin`, exact four-centre integrals.
///
/// Uses `options.gw`, `options.tamm_dancoff` and `options.kernel_broadening`;
/// supplied quasiparticle energies are not supported.
/// The excited-state total-energy gradient is this plus the RHF gradient.
pub fn closed_shell_bse_gradient<'s>(
    molecule: &mut Molecule,
    reference: &RhfResult,
    options: &BseOptions,
    integrals: GwIntegralSource<'_>,
    spin: BseSpin,
    state: impl Into<BseStateSelection<'s>>,
    gradient_options: &GwGradientOptions,
) -> Result<BseGradientResult> {
    options.require_standard_derivatives()?;
    if options.quasiparticle_energies.is_some() {
        bail!("the BSE gradient cannot differentiate externally supplied quasiparticle energies");
    }
    let packed = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| anyhow!("the BSE gradient needs the packed AO ERIs of the SCF"))?;
    let gw_reference = reference_from_restricted_hartree_fock(reference)?;
    let windows = windows_for(reference, &options.gw)?;
    let factors = integrals.bse_forward_factors(&reference.molecular_orbitals, gradient_options)?;
    let backend = integrals.integrals(
        packed,
        &gw_reference,
        &windows,
        factors.as_ref(),
        gradient_options,
    )?;
    let shift = vec![0.0; windows.green().active_orbital_count()];
    let scissor = gradient_options.solved_range(&windows);
    let forward = bse_forward(
        backend.as_ref(),
        &gw_reference,
        &windows,
        BseModel {
            scissor: scissor.as_ref(),
            static_shift: &shift,
            kohn_sham_exchange: None,
            g0w0: &options.gw.g0w0,
            self_consistency: options.self_consistency.as_ref(),
            tamm_dancoff: options.tamm_dancoff,
            spin,
            local: None,
            kernel_broadening: options.kernel_broadening,
        },
    )?;
    let state = select_state(
        &forward,
        &reference.molecular_orbitals,
        &reference.overlap,
        state.into(),
    )?;
    drop(backend);
    let leading_configuration = forward.leading_configuration(state)?;
    let excitation_energies = forward.excitations.clone();
    let mo_adjoint = forward.molecular_orbital_adjoint(
        state,
        integrals,
        factors,
        &reference.molecular_orbitals,
        gradient_options.max_memory_mb,
    )?;
    let relaxation = rhf_relaxed_gradient(molecule, reference, &mo_adjoint, gradient_options)?;
    Ok(BseGradientResult {
        state,
        leading_configuration,
        excitation_energy: excitation_energies[state],
        excitation_energies,
        gradient: relaxation.gradient.clone(),
        relaxation,
    })
}
