//! Reverse-mode derivative of spectral G0W0 quasiparticle energies.
//!
//! # What is differentiated
//!
//! The forward model is the one `restricted_g0w0_split` evaluates:
//!
//! ```text
//! K      = L (Delta + 4 V) L,      L = diag(sqrt(Delta)),   K = Q lambda Q^T
//! Om_m   = sqrt(lambda_m),         (X+Y)_{m,jb} = Q_{jb,m} L_jb / sqrt(Om_m)
//! rho    = sum_jb (pq|jb) (X+Y)_{m,jb}
//! Sig(p,w) = sum_{q,m} 2 rho_pqm^2 G(w - eps_q + s_q Om_m),  G(g) = g/(g^2+eta^2)
//! ```
//!
//! or, with the SRG [`SelfEnergyRegularisation`], `G(g) = (1 - e^{-2 s g^2})/g`.
//! The reverse pass needs only `G`, `G'` and `G''`, so both kernels share it.
//!
//! with `s_q = +1` for occupied and `-1` for virtual `q`, `Delta_jb = eps_b -
//! eps_j` and `V = (ia|jb)`.  The objective is `F = sum_p sbar_p E_p` for a
//! seed vector over the Green's-function window.
//!
//! # Why the eigenvectors are never differentiated
//!
//! For fixed `(p,q)` the self-energy is a quadratic form of a matrix function,
//! `(L u)^T f(K) (L u)` with `u = (pq|.)` and `f(lambda) = 2 lambda^{-1/2}
//! H(sqrt(lambda))`.  Its derivative with respect to `K` is the Daleckii-Krein
//! formula: in the eigenbasis, `Kbar_mn = sum f[lambda_m, lambda_n] y_m y_n`
//! with the divided difference `f[.,.]` and `y = Q^T L u`.  Divided
//! differences stay finite when RPA eigenvalues are degenerate, which an
//! eigenvector-by-eigenvector derivative does not.
//!
//! # Output
//!
//! Adjoints of the three primitive inputs: every orbital energy, the `(ia|jb)`
//! screening block and the `(pq|jb)` vertex block, plus the static shift.  The
//! orbital-relaxation layer turns these into a nuclear gradient.

use anyhow::{bail, ensure, Result};
use ndarray::{Array2, Array3, Array4};

use super::super::integrals::GwIntegrals;
use super::super::orbital_windows::GwOrbitalWindows;
use super::super::quasiparticle::{
    solve_quasiparticle_equation_seeded, QuasiparticleEnergies, QuasiparticleOptions,
    QuasiparticleSolver,
};
use super::super::screening::{
    direct_rpa_screening, particle_hole_energies, ResponseKernel, ScreeningOptions,
};
use super::super::self_energy::{SelfEnergyRegularisation, SpectralSelfEnergy};

/// Eigenvalue pairs closer than this (relative) use the derivative limit of
/// the divided difference instead of the difference quotient.
const DEGENERATE_EIGENVALUE_RELATIVE: f64 = 1.0e-7;

/// Everything the reverse pass needs from the forward calculation.
#[derive(Clone, Debug)]
pub(crate) struct SpectralG0W0Forward {
    /// Reference orbital energies, every orbital: the inhomogeneity of the
    /// quasiparticle equation.
    pub orbital_energies: Vec<f64>,
    /// Energies at the poles of `G` (the reference for G0W0, the converged
    /// quasiparticle energies inside the window for evGW).
    pub pole_energies: Vec<f64>,
    /// Energies whose particle-hole gaps build `W`.
    pub screening_energies: Vec<f64>,
    pub windows: GwOrbitalWindows,
    /// `Sig_x - v_xc` per Green's-function orbital; zero for Hartree-Fock.
    pub static_shift: Vec<f64>,
    pub broadening: f64,
    /// The pole-term kernel of `Sig_c`.
    pub regularisation: SelfEnergyRegularisation,
    /// `Om_m`, ascending.
    pub excitations: Vec<f64>,
    /// `(X+Y)`, row = state, column = `jb` of the screening window.
    pub x_plus_y: Array2<f64>,
    /// `rho(p,q,m)` over the Green's-function window.
    pub density: Array3<f64>,
    /// `(ia|jb)` over the screening window.
    pub coulomb: Array4<f64>,
    /// `(pq|jb)`: `pq` over the Green's-function window, `jb` over the
    /// screening window.
    pub vertex: Array4<f64>,
    pub quasiparticle: QuasiparticleEnergies,
    pub solver: QuasiparticleSolver,
    /// `Some(a_x)` for a Kohn-Sham reference, whose shift is
    /// `(1 - a_x) Sig_x - v_xc`; `None` for Hartree-Fock (no shift).
    pub kohn_sham_exchange: Option<f64>,
    /// `Some` when this is the fixed point of eigenvalue-self-consistent GW.
    pub self_consistency: Option<SelfConsistency>,
    /// Absolute MO range whose quasiparticle equations are solved; every other
    /// orbital of the Green's-function window takes its reference energy plus
    /// the HOMO (occupied) or LUMO (virtual) correction. `None`: all solved.
    pub scissor: Option<std::ops::Range<usize>>,
}

/// Applies the frontier scissor to raw roots `raw` of the Green's window.
///
/// `E_p = Q_p` inside `solved`; outside, `E_p = eps_p + Q_H - eps_H`
/// (occupied) or `eps_p + Q_L - eps_L` (virtual).
pub(crate) fn scissored(
    raw: &[f64],
    base: &[f64],
    windows: &GwOrbitalWindows,
    solved: Option<&std::ops::Range<usize>>,
) -> Vec<f64> {
    let Some(solved) = solved else {
        return raw.to_vec();
    };
    let green = windows.green();
    let offset = green.active_orbitals().start;
    let homo = green.active_occupied().end - 1;
    let lumo = green.active_virtual().start;
    let occupied_shift = raw[homo - offset] - base[homo];
    let virtual_shift = raw[lumo - offset] - base[lumo];
    (0..raw.len())
        .map(|local| {
            let p = offset + local;
            if solved.contains(&p) {
                raw[local]
            } else if p <= homo {
                base[p] + occupied_shift
            } else {
                base[p] + virtual_shift
            }
        })
        .collect()
}

/// Which energies an evGW fixed point iterates.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SelfConsistency {
    /// `W` built from the reference spectrum (`evGW0`).
    pub frozen_screening: bool,
}

mod kernel;

/// Dimensionless amplitude derivatives of W(0) in just the (ij,ab)
/// and (ib,aj) sectors. The former borrows the exchange adjoint buffer.
/// The latter vanishes identically in TDA. Broadening is in Hartree.
#[derive(Debug)]
pub(crate) struct StaticKernelSeed<'a> {
    pub resonant: ndarray::ArrayView2<'a, f64>,
    pub coupling: Option<Array2<f64>>,
    pub broadening: f64,
}

/// Adjoints of the primitive inputs of the spectral G0W0 energies.
#[derive(Clone, Debug)]
pub(crate) struct SpectralG0W0Adjoint {
    /// `dF/d eps_p`, every orbital, when all three energy roles below are the
    /// reference energies (G0W0): their sum.
    pub orbital_energies: Vec<f64>,
    /// Adjoint of the inhomogeneity (and linearisation point) alone.
    pub base_energies: Vec<f64>,
    /// Adjoint of the pole energies of `G`.
    pub pole_energies: Vec<f64>,
    /// Adjoint of the energies building the screening gaps.
    pub screening_energies: Vec<f64>,
    /// `dF/d (ia|jb)`, screening window, `[i, a, j, b]`.
    pub coulomb: Array4<f64>,
    /// `dF/d (pq|jb)`, `[p, q, j, b]`.
    pub vertex: Array4<f64>,
    /// `dF/d shift_p`.
    pub static_shift: Vec<f64>,
}

/// Runs the forward spectral G0W0 and keeps what the reverse pass needs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spectral_g0w0_forward(
    integrals: &dyn GwIntegrals,
    orbital_energies: &[f64],
    windows: &GwOrbitalWindows,
    static_shift: &[f64],
    screening: &ScreeningOptions,
    broadening: f64,
    regularisation: SelfEnergyRegularisation,
    quasiparticle: &QuasiparticleOptions,
    kohn_sham_exchange: Option<f64>,
) -> Result<SpectralG0W0Forward> {
    spectral_gw_forward(
        integrals,
        GwEnergies {
            base: orbital_energies,
            poles: orbital_energies,
            screening: orbital_energies,
        },
        windows,
        static_shift,
        screening,
        broadening,
        regularisation,
        quasiparticle,
        kohn_sham_exchange,
        None,
    )
}

/// The three roles orbital energies play in one GW evaluation.
#[derive(Clone, Copy)]
pub(crate) struct GwEnergies<'a> {
    pub base: &'a [f64],
    pub poles: &'a [f64],
    pub screening: &'a [f64],
}

/// One GW evaluation with separate base, pole and screening energies, the
/// quasiparticle solve optionally seeded (evGW at its fixed point).
#[allow(clippy::too_many_arguments)]
pub(crate) fn spectral_gw_forward(
    integrals: &dyn GwIntegrals,
    energies: GwEnergies<'_>,
    windows: &GwOrbitalWindows,
    static_shift: &[f64],
    screening: &ScreeningOptions,
    broadening: f64,
    regularisation: SelfEnergyRegularisation,
    quasiparticle: &QuasiparticleOptions,
    kohn_sham_exchange: Option<f64>,
    seed: Option<&[f64]>,
) -> Result<SpectralG0W0Forward> {
    if screening.tamm_dancoff || screening.kernel != ResponseKernel::Direct {
        bail!(
            "the analytic GW gradient is implemented for the full (non-TDA) direct-RPA \
             screening only"
        );
    }
    let green = windows.green();
    ensure!(
        static_shift.len() == green.active_orbital_count(),
        "the static shift covers {} orbitals but the Green's-function window has {}",
        static_shift.len(),
        green.active_orbital_count()
    );
    let rpa = direct_rpa_screening(integrals, energies.screening, windows.screening(), 0, screening)?;
    let coulomb = integrals.occupied_virtual_pairs(0, 0)?;
    let vertex = integrals.orbital_pair_occupied_virtual(0, 0)?;
    // The adjoint retains u(pq,ia). Project those same rows onto the
    // RPA modes (rho in Eh) once, without a second integral transform.
    let g = green.active_orbital_count();
    let m = rpa.excitations.len();
    let pairs = windows.screening().particle_hole_dimension();
    ensure!(vertex.dim() == (g, g, windows.screening().active_occupied_count(),
        windows.screening().active_virtual_count()), "GW vertex dimensions mismatch");
    let density = {
        let ordered = vertex.as_standard_layout();
        let rows = ordered.view().into_shape((g * g, pairs))?;
        let mut out = Array2::zeros((g * g, m));
        ndarray::linalg::general_mat_mul(1., &rows, &rpa.x_plus_y.t(), 0., &mut out);
        out.into_shape((g, g, m))?
    };
    let spectral = SpectralSelfEnergy::with_base_energies(
        energies.poles,
        energies.base,
        green,
        &rpa.excitations,
        &density,
        broadening,
    )?
    .with_regularisation(regularisation)?;
    let qp = solve_quasiparticle_equation_seeded(&spectral, static_shift, quasiparticle, seed)?;
    Ok(SpectralG0W0Forward {
        orbital_energies: energies.base.to_vec(),
        pole_energies: energies.poles.to_vec(),
        screening_energies: energies.screening.to_vec(),
        windows: windows.clone(),
        static_shift: static_shift.to_vec(),
        broadening,
        regularisation,
        excitations: rpa.excitations,
        x_plus_y: rpa.x_plus_y,
        density,
        coulomb,
        vertex,
        quasiparticle: qp,
        solver: quasiparticle.solver,
        kohn_sham_exchange,
        self_consistency: None,
        scissor: None,
    })
}

/// How one quasiparticle energy depends on the self-energy.
#[derive(Clone, Copy, Debug)]
struct QuasiparticleSensitivity {
    /// Frequency at which `Sig` and `Sig'` are evaluated.
    frequency: f64,
    /// Weight of `Sig(p, w)` at fixed `w`.
    value_weight: f64,
    /// Weight of `Sig'(p, w)` at fixed `w`.
    slope_weight: f64,
    /// Weight of the base orbital energy `eps_p`.
    base_weight: f64,
    /// Weight of the static shift.
    shift_weight: f64,
    /// Whether the evaluation frequency itself moves with `eps_p`.
    frequency_follows_reference: bool,
}

impl SpectralG0W0Forward {
    fn green_offset(&self) -> usize {
        self.windows.green().active_orbitals().start
    }

    fn green_occupied(&self) -> usize {
        self.windows.green().active_occupied_count()
    }

    /// `Sig(p, w)` and `Sig'(p, w)`, local Green's-function indices.
    fn self_energy(&self, p: usize, frequency: f64) -> (f64, f64) {
        let offset = self.green_offset();
        let occupied = self.green_occupied();
        let (mut value, mut slope) = (0.0, 0.0);
        for q in 0..self.density.dim().1 {
            let sign = if q < occupied { 1.0 } else { -1.0 };
            let energy = self.pole_energies[offset + q];
            for (m, excitation) in self.excitations.iter().enumerate() {
                let rho = self.density[(p, q, m)];
                let (g, g1, _) = self.regularisation.propagator(frequency - energy + sign * excitation, self.broadening);
                value += 2.0 * rho * rho * g;
                slope += 2.0 * rho * rho * g1;
            }
        }
        (value, slope)
    }

    fn sensitivity(&self, p: usize, seed: f64) -> Result<QuasiparticleSensitivity> {
        let base = self.orbital_energies[self.green_offset() + p];
        let shift = self.static_shift[p];
        let energy = self.quasiparticle.energies[p];
        let implicit = match self.solver {
            QuasiparticleSolver::Linearised => false,
            QuasiparticleSolver::Newton => self.quasiparticle.converged[p],
            QuasiparticleSolver::SpectralScan => {
                let (sigma, _) = self.self_energy(p, energy);
                let residual = (energy - base - shift - sigma).abs();
                if residual > 1.0e-6 {
                    bail!(
                        "the spectral-scan quasiparticle energy of orbital {p} leaves a residual \
                         of {residual:.3e} Eh; it is not a root and cannot be differentiated"
                    );
                }
                true
            }
        };
        if implicit {
            // Implicit-function theorem at the root: dE = Z (d eps_p + d shift
            // + dSig|_w).
            let (_, slope) = self.self_energy(p, energy);
            let renormalisation = 1.0 / (1.0 - slope);
            let weight = seed * renormalisation;
            Ok(QuasiparticleSensitivity {
                frequency: energy,
                value_weight: weight,
                slope_weight: 0.0,
                base_weight: weight,
                shift_weight: weight,
                frequency_follows_reference: false,
            })
        } else {
            // E = eps + Z (shift + Sig(eps)), Z = 1/(1 - Sig'(eps)).
            let (sigma, slope) = self.self_energy(p, base);
            let renormalisation = 1.0 / (1.0 - slope);
            Ok(QuasiparticleSensitivity {
                frequency: base,
                value_weight: seed * renormalisation,
                slope_weight: seed * (shift + sigma) * renormalisation * renormalisation,
                base_weight: seed,
                shift_weight: seed * renormalisation,
                frequency_follows_reference: true,
            })
        }
    }

    /// The objective `sum_p seed_p E_p` and its adjoints.
    pub(crate) fn adjoint(&self, seed: &[f64]) -> Result<SpectralG0W0Adjoint> {
        self.adjoint_with_kernel(seed, None)
    }

    /// Adjoints of `sum_p seed_p E_p + T`, where the optional static-kernel
    /// term is
    ///
    /// ```text
    /// T = 4 sum_{pq,rs} c_{pq,rs} sum_m rho_pq,m rho_rs,m Om_m/(Om_m^2 + eta^2)
    ///   = 4 sum c_{pq,rs} (L u_pq)^T (K + eta^2)^{-1} (L u_rs)
    /// ```
    ///
    /// over the screening window's active orbitals: the BSE `W(0)` kernel
    /// contracted with its amplitude adjoint.  Its eigenbasis adjoint uses the
    /// exact divided difference `-1/((lambda_m+eta^2)(lambda_n+eta^2))`.
    ///
    /// `seed` is on the reported (scissored) energies; the scissor is pulled
    /// back onto the raw roots and the reference energies first.
    pub(crate) fn adjoint_with_kernel(
        &self,
        seed: &[f64],
        kernel: Option<&StaticKernelSeed<'_>>,
    ) -> Result<SpectralG0W0Adjoint> {
        self.adjoint_into(seed, kernel, Some(Array4::zeros(self.vertex.dim())))
    }

    /// Propagate a seed into a caller-owned (pq|jb) adjoint. The evGW
    /// Jacobian action needs only energies, so None suppresses this large
    /// tensor and returns an empty vertex for that internal pass. The
    /// final solve adds to the explicit kernel derivative in place.
    fn adjoint_into(
        &self,
        seed: &[f64],
        kernel: Option<&StaticKernelSeed<'_>>,
        vertex: Option<Array4<f64>>,
    ) -> Result<SpectralG0W0Adjoint> {
        let Some(solved) = &self.scissor else {
            return self.raw_adjoint_with_kernel(seed, kernel, vertex);
        };
        let green = self.windows.green();
        ensure!(seed.len() == green.active_orbital_count(), "quasiparticle seed size");
        let offset = green.active_orbitals().start;
        let homo = green.active_occupied().end - 1;
        let lumo = green.active_virtual().start;
        let mut raw = vec![0.0; seed.len()];
        let mut base = vec![0.0; self.orbital_energies.len()];
        for (local, value) in seed.iter().enumerate() {
            let p = offset + local;
            if solved.contains(&p) {
                raw[local] += value;
            } else {
                let anchor = if p <= homo { homo } else { lumo };
                raw[anchor - offset] += value;
                base[p] += value;
                base[anchor] -= value;
            }
        }
        let mut adjoint = self.raw_adjoint_with_kernel(&raw, kernel, vertex)?;
        for (q, value) in base.iter().enumerate() {
            adjoint.base_energies[q] += value;
            adjoint.orbital_energies[q] += value;
        }
        Ok(adjoint)
    }

    /// [`Self::adjoint_into`] with the seed on the raw roots. Dropping
    /// the integral output still requires the gap part of d(L u) for W.
    fn raw_adjoint_with_kernel(
        &self,
        seed: &[f64],
        kernel: Option<&StaticKernelSeed<'_>>,
        vertex: Option<Array4<f64>>,
    ) -> Result<SpectralG0W0Adjoint> {
        let green = self.windows.green();
        let screening = self.windows.screening();
        let green_count = green.active_orbital_count();
        ensure!(
            seed.len() == green_count,
            "the quasiparticle seed covers {} orbitals but the window has {green_count}",
            seed.len()
        );
        let green_offset = green.active_orbitals().start;
        let green_occupied = green.active_occupied_count();
        let occupied = screening.active_occupied_count();
        let virtuals = screening.active_virtual_count();
        let pairs = occupied * virtuals;
        let states = self.excitations.len();
        ensure!(states == pairs, "the RPA spectrum is not complete");

        let gaps = particle_hole_energies(&self.screening_energies, screening)?;
        let root_gaps: Vec<f64> = gaps.iter().map(|gap| gap.sqrt()).collect();
        let eigenvalues: Vec<f64> = self.excitations.iter().map(|om| om * om).collect();
        // Q_{r,m} recovered from (X+Y).
        let mut eigenvectors = Array2::<f64>::zeros((pairs, states));
        for m in 0..states {
            let scale = self.excitations[m].sqrt();
            for r in 0..pairs {
                eigenvectors[(r, m)] = self.x_plus_y[(m, r)] * scale / root_gaps[r];
            }
        }

        let orbitals = self.orbital_energies.len();
        let mut base_bar = vec![0.0; orbitals];
        let mut pole_bar = vec![0.0; orbitals];
        let mut screening_bar = vec![0.0; orbitals];
        let mut shift_bar = vec![0.0; green_count];
        let keep_vertex = vertex.is_some();
        ensure!(keep_vertex || kernel.is_none(), "kernel derivative needs a vertex destination");
        let mut vertex_bar = vertex.unwrap_or_default();
        // Eigenbasis adjoint of K and explicit adjoint of L.
        let mut kbar_eigen = Array2::<f64>::zeros((states, states));
        let mut root_gap_bar = vec![0.0; pairs];

        let active: Vec<usize> = (0..green_count).filter(|&p| seed[p] != 0.0).collect();
        // Work in p panels, like the outer Green-orbital loop in MolGW
        // m_gw_selfenergy_analytic. Bound each y/fy panel to ~4 MiB
        // (one full q row is the minimum). The divided differences and
        // all primitive adjoints are additive in p, including degeneracies.
        let chunk = ((512 * 1024) / (green_count * states).max(1)).max(1);
        for active in active.chunks(chunk) {
            let rows = active.len() * green_count;
            // y_{pq,m} = rho sqrt(Om); fy = f(lambda_m) y.
            let mut y = Array2::<f64>::zeros((rows, states));
            let mut fy = Array2::<f64>::zeros((rows, states));
            let mut sensitivities = Vec::with_capacity(active.len());
            for (slot, &p) in active.iter().enumerate() {
                let sens = self.sensitivity(p, seed[p])?;
                sensitivities.push(sens);
                base_bar[green_offset + p] += sens.base_weight;
                shift_bar[p] += sens.shift_weight;
                let mut frequency_bar = 0.0;
                for q in 0..green_count {
                    let row = slot * green_count + q;
                    let sign = if q < green_occupied { 1.0 } else { -1.0 };
                    let energy = self.pole_energies[green_offset + q];
                    let mut energy_bar = 0.0;
                    for m in 0..states {
                        let om = self.excitations[m];
                        let rho = self.density[(p, q, m)];
                        let (g, g1, g2) =
                            self.regularisation.propagator(sens.frequency - energy + sign * om, self.broadening);
                        let h = sens.value_weight * g + sens.slope_weight * g1;
                        let h_gap = sens.value_weight * g1 + sens.slope_weight * g2;
                        let pole = 2.0 * rho * rho * h_gap;
                        energy_bar -= pole;
                        frequency_bar += pole;
                        let ym = rho * om.sqrt();
                        y[(row, m)] = ym;
                        fy[(row, m)] = 2.0 * h / om * ym;
                        // Diagonal divided difference f'(lambda_m).
                        let derivative = -h / (om * om * om) + sign * h_gap / (om * om);
                        kbar_eigen[(m, m)] += derivative * ym * ym;
                    }
                    pole_bar[green_offset + q] += energy_bar;
                }
                if sens.frequency_follows_reference {
                    base_bar[green_offset + p] += frequency_bar;
                }
            }

            // Off-diagonal divided differences.
            let a = fy.t().dot(&y);
            for m in 0..states {
                for n in 0..states {
                    if m == n {
                        continue;
                    }
                    let (lm, ln) = (eigenvalues[m], eigenvalues[n]);
                    let separation = lm - ln;
                    if separation.abs() > DEGENERATE_EIGENVALUE_RELATIVE * lm.abs().max(ln.abs()) {
                        kbar_eigen[(m, n)] += (a[(m, n)] - a[(n, m)]) / separation;
                    } else {
                        // Derivative limit at the midpoint.
                        let om = (0.5 * (lm + ln)).sqrt();
                        let mut value = 0.0;
                        for (slot, sens) in sensitivities.iter().enumerate() {
                            for q in 0..green_count {
                                let row = slot * green_count + q;
                                let sign = if q < green_occupied { 1.0 } else { -1.0 };
                                let energy = self.pole_energies[green_offset + q];
                                let (g, g1, g2) =
                                    self.regularisation.propagator(sens.frequency - energy + sign * om, self.broadening);
                                let h = sens.value_weight * g + sens.slope_weight * g1;
                                let h_gap = sens.value_weight * g1 + sens.slope_weight * g2;
                                let derivative = -h / (om * om * om) + sign * h_gap / (om * om);
                                value += derivative * y[(row, m)] * y[(row, n)];
                            }
                        }
                        kbar_eigen[(m, n)] += value;
                    }
                }
            }

            drop(a);
            drop(y);
            // Explicit (L u) dependence: ubar = 2 L Q (f y), Lbar = 2 u Q (f y).
            let projected = fy.dot(&eigenvectors.t()); // rows x pairs
            for (slot, &p) in active.iter().enumerate() {
                for q in 0..green_count {
                    let row = slot * green_count + q;
                    for j in 0..occupied {
                        for b in 0..virtuals {
                            let r = j * virtuals + b;
                            let value = projected[(row, r)];
                            if keep_vertex {
                                vertex_bar[(p, q, j, b)] += 2.0 * root_gaps[r] * value;
                            }
                            root_gap_bar[r] += 2.0 * self.vertex[(p, q, j, b)] * value;
                        }
                    }
                }
            }
        }

        if let Some(kernel) = kernel {
            kernel.accumulate(
                screening.active_orbitals().start - green_offset,
                &self.density,
                &self.excitations,
                &self.vertex,
                &root_gaps,
                &eigenvectors,
                &mut kbar_eigen,
                &mut vertex_bar,
                &mut root_gap_bar,
            )?;
        }

        let coulomb_bar = self.finish_screening_adjoint(
            &kbar_eigen,
            &eigenvectors,
            &gaps,
            &root_gaps,
            &mut root_gap_bar,
            &mut screening_bar,
        );
        let orbital_bar: Vec<f64> = (0..orbitals)
            .map(|q| base_bar[q] + pole_bar[q] + screening_bar[q])
            .collect();

        Ok(SpectralG0W0Adjoint {
            orbital_energies: orbital_bar,
            base_energies: base_bar,
            pole_energies: pole_bar,
            screening_energies: screening_bar,
            coulomb: coulomb_bar,
            vertex: vertex_bar,
            static_shift: shift_bar,
        })
    }

    /// Maps the eigenbasis adjoint of `K` onto `(ia|jb)` and the gaps.
    fn finish_screening_adjoint(
        &self,
        kbar_eigen: &Array2<f64>,
        eigenvectors: &Array2<f64>,
        gaps: &[f64],
        root_gaps: &[f64],
        root_gap_bar: &mut [f64],
        orbital_bar: &mut [f64],
    ) -> Array4<f64> {
        let screening = self.windows.screening();
        let occupied = screening.active_occupied_count();
        let virtuals = screening.active_virtual_count();
        let pairs = occupied * virtuals;
        let kbar = eigenvectors.dot(kbar_eigen).dot(&eigenvectors.t());
        let mut coulomb_bar = Array4::<f64>::zeros((occupied, virtuals, occupied, virtuals));
        let mut gap_bar = vec![0.0; pairs];
        for r in 0..pairs {
            let (i, a) = (r / virtuals, r % virtuals);
            for s in 0..pairs {
                let (j, b) = (s / virtuals, s % virtuals);
                let k_sym = 0.5 * (kbar[(r, s)] + kbar[(s, r)]);
                // M = Delta + 4 V, K = L M L.
                let m_value =
                    4.0 * self.coulomb[(i, a, j, b)] + if r == s { gaps[r] } else { 0.0 };
                let m_bar = root_gaps[r] * k_sym * root_gaps[s];
                coulomb_bar[(i, a, j, b)] += 4.0 * m_bar;
                if r == s {
                    gap_bar[r] += m_bar;
                }
                root_gap_bar[r] += 2.0 * k_sym * m_value * root_gaps[s];
            }
        }
        let occupied_offset = screening.active_occupied().start;
        let virtual_offset = screening.active_virtual().start;
        for r in 0..pairs {
            let total = gap_bar[r] + root_gap_bar[r] / (2.0 * root_gaps[r]);
            let (i, a) = (r / virtuals, r % virtuals);
            orbital_bar[virtual_offset + a] += total;
            orbital_bar[occupied_offset + i] -= total;
        }
        coulomb_bar
    }

    /// `sum_p seed_p E_p`.
    pub(crate) fn objective(&self, seed: &[f64]) -> f64 {
        seed.iter()
            .zip(&self.energies())
            .map(|(s, e)| s * e)
            .sum()
    }
}

impl SpectralG0W0Forward {
    /// The reported quasiparticle energies of the Green's window (scissored).
    pub(crate) fn energies(&self) -> Vec<f64> {
        scissored(
            &self.quasiparticle.energies,
            &self.orbital_energies,
            &self.windows,
            self.scissor.as_ref(),
        )
    }

    /// Adjoint of `sum_p seed_p E_p + T` for one-shot and self-consistent GW.
    ///
    /// For evGW, `seed` is `dF/dE` at the fixed point `E* = G(E*, theta)`,
    /// where `G` is one quasiparticle solve with poles (and, unless `W` is
    /// frozen, screening gaps) at `E*`. With `J = dG/dE` restricted to the
    /// Green's-function window,
    ///
    /// ```text
    /// (1 - J^T) u = seed + [dT/dE*],     dF/dtheta = u^T dG/dtheta + dT/dtheta
    /// ```
    ///
    /// `J^T u` is one reverse pass with seed `u` (its pole and screening
    /// adjoints on the window), so the system is solved by GMRES with one
    /// reverse pass per iteration.
    pub(crate) fn full_adjoint(
        &self,
        seed: &[f64],
        kernel: Option<&StaticKernelSeed<'_>>,
    ) -> Result<SpectralG0W0Adjoint> {
        let Some(self_consistency) = self.self_consistency else {
            return self.adjoint_with_kernel(seed, kernel);
        };
        let green = self.windows.green();
        let count = green.active_orbital_count();
        let offset = green.active_orbitals().start;
        let frozen = self_consistency.frozen_screening;
        let window = offset..offset + count;
        let iterated = |adjoint: &SpectralG0W0Adjoint| -> Vec<f64> {
            window
                .clone()
                .map(|q| {
                    adjoint.pole_energies[q]
                        + if frozen { 0.0 } else { adjoint.screening_energies[q] }
                })
                .collect()
        };

        // Explicit dependence of the kernel term on E* (its screening gaps).
        let zero = vec![0.0; count];
        let mut kernel_part = match kernel {
            Some(kernel) => Some(self.adjoint_with_kernel(&zero, Some(kernel))?),
            None => None,
        };
        let mut rhs = seed.to_vec();
        if let Some(part) = &kernel_part {
            for (slot, value) in iterated(part).into_iter().enumerate() {
                rhs[slot] += value;
            }
        }
        let u = gmres(
            |vector| {
                let pass = self.adjoint_into(vector, None, None)?;
                let jacobian = iterated(&pass);
                Ok(vector.iter().zip(&jacobian).map(|(v, j)| v - j).collect())
            },
            &rhs,
            1.0e-12,
            count.min(200),
        )?;
        // Transfer the existing vertex allocation, including its weights.
        let vertex = kernel_part.as_mut()
            .map(|part| std::mem::take(&mut part.vertex))
            .unwrap_or_else(|| Array4::zeros(self.vertex.dim()));
        let mut total = self.adjoint_into(&u, None, Some(vertex))?;
        if let Some(part) = kernel_part {
            total.coulomb += &part.coulomb;
            for q in 0..total.base_energies.len() {
                total.base_energies[q] += part.base_energies[q];
                total.pole_energies[q] += part.pole_energies[q];
                total.screening_energies[q] += part.screening_energies[q];
            }
        }
        // Reference-energy adjoint: the base, plus pole and screening
        // energies that are not iterated (outside the window, or W frozen).
        for q in 0..total.orbital_energies.len() {
            let inside = window.contains(&q);
            total.orbital_energies[q] = total.base_energies[q]
                + if inside { 0.0 } else { total.pole_energies[q] }
                + if inside && !frozen { 0.0 } else { total.screening_energies[q] };
        }
        Ok(total)
    }
}

/// Dense GMRES without restart for a small non-symmetric system `A x = b`.
pub(crate) fn gmres<F>(mut apply: F, rhs: &[f64], tolerance: f64, max_iterations: usize) -> Result<Vec<f64>>
where
    F: FnMut(&[f64]) -> Result<Vec<f64>>,
{
    let n = rhs.len();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let beta = norm(rhs);
    if beta == 0.0 {
        return Ok(vec![0.0; n]);
    }
    let limit = max_iterations.max(1).min(n.max(1));
    let mut basis: Vec<Vec<f64>> = vec![rhs.iter().map(|x| x / beta).collect()];
    let mut hessenberg = vec![vec![0.0; limit]; limit + 1];
    let (mut cosines, mut sines) = (vec![0.0; limit], vec![0.0; limit]);
    let mut residual = vec![0.0; limit + 1];
    residual[0] = beta;
    let mut steps = 0;
    for k in 0..limit {
        let mut w = apply(&basis[k])?;
        for (j, v) in basis.iter().enumerate() {
            let h: f64 = w.iter().zip(v).map(|(a, b)| a * b).sum();
            hessenberg[j][k] = h;
            for (wi, vi) in w.iter_mut().zip(v) {
                *wi -= h * vi;
            }
        }
        let h_next = norm(&w);
        hessenberg[k + 1][k] = h_next;
        for j in 0..k {
            let temp = cosines[j] * hessenberg[j][k] + sines[j] * hessenberg[j + 1][k];
            hessenberg[j + 1][k] = -sines[j] * hessenberg[j][k] + cosines[j] * hessenberg[j + 1][k];
            hessenberg[j][k] = temp;
        }
        let denominator = hessenberg[k][k].hypot(hessenberg[k + 1][k]);
        cosines[k] = hessenberg[k][k] / denominator;
        sines[k] = hessenberg[k + 1][k] / denominator;
        hessenberg[k][k] = denominator;
        hessenberg[k + 1][k] = 0.0;
        residual[k + 1] = -sines[k] * residual[k];
        residual[k] *= cosines[k];
        steps = k + 1;
        if residual[k + 1].abs() <= tolerance * beta || h_next == 0.0 {
            break;
        }
        basis.push(w.iter().map(|x| x / h_next).collect());
    }
    if residual[steps].abs() > 1.0e-8 * beta {
        bail!(
            "the evGW adjoint GMRES stopped at relative residual {:.3e}",
            residual[steps].abs() / beta
        );
    }
    let mut y = vec![0.0; steps];
    for i in (0..steps).rev() {
        let mut value = residual[i];
        for j in i + 1..steps {
            value -= hessenberg[i][j] * y[j];
        }
        y[i] = value / hessenberg[i][i];
    }
    let mut x = vec![0.0; n];
    for (j, coefficient) in y.iter().enumerate() {
        for (xi, vi) in x.iter_mut().zip(&basis[j]) {
            *xi += coefficient * vi;
        }
    }
    Ok(x)
}
