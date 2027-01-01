//! Gradient of contour-deformation G0W0 quasiparticle energies (RI).
//!
//! # The forward model (Behemoth's `ContourDeformationSelfEnergy`)
//!
//! With whitened factors `b_r` (occupied-virtual pairs, gaps `Delta_r`) and
//! `B_pq` (active pairs), all in the orthonormal auxiliary basis:
//!
//! ```text
//! chi(iv)  = -4 sum_r b_r b_r^T Delta_r/(Delta_r^2 + v^2)
//! chi(x)   = -4 sum_r b_r b_r^T Delta_r/(Delta_r^2 - x^2)      (real x)
//! Wc(z)    = (1 - chi(z))^-1 - 1,       W~_pq(z) = B_pq^T Wc(z) B_pq
//! Sig_p(w) = -(1/pi) sum_k w_k sum_q [W~_pq(iv_k) - W~_pq(0)] D/(D^2 + v_k^2)
//!          - sum_q sgn(D) W~_pq(0)/2,                              D = w - eps_q
//!          + sum_q s_q h_q W~_pq(x_q)         (residues of crossed poles)
//! ```
//!
//! `x_q = eps_q - w` (occupied, `s = -1`) or `w - eps_q` (virtual, `s = +1`),
//! included when `x_q >= 0`, `h_q = 1/2` on the contour.
//!
//! # The reverse pass
//!
//! The imaginary-axis integral carries the static subtraction of the forward
//! code, `[W~(iv) - W~(0)]` in the integrand plus `-sgn(D) W~(0)/2`, so `W(i0)`
//! is one more node of the reverse pass.
//!
//! At fixed quadrature: `Wbar(z)` from each node, `chibar = eps^-1 Wbar eps^-1`,
//! then the factor and gap adjoints; the residue frequencies move with
//! `eps_q`. The quasiparticle weight uses the exact `dSig/dw`, residues
//! included (the forward Newton uses a finite-difference residue slope, which
//! changes the path to the root, not the root).
//!
//! Newton quasiparticle energies only: the linearised energy evaluates `Sig`
//! at `w = eps_p`, where the `q = p` residue jumps by `W~_pp(0)` while the
//! quadrature cannot resolve the matching step of the integral, so it is not
//! a differentiable function of the geometry.

use anyhow::{anyhow, bail, ensure, Result};
use ndarray::{s, Array2, Array3, Axis};

use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule::Molecule;

use super::super::imaginary_quadrature::{ImaginaryQuadrature, ImaginaryQuadratureOptions};
use super::super::orbital_window::OrbitalWindow;
use super::super::quasiparticle::{solve_quasiparticle_equation, QuasiparticleSolver};
use super::super::reference::GwReference;
use super::super::restricted_driver::{
    reference_from_restricted_hartree_fock, window_for, GwOptions,
};
use super::super::screening_imaginary::{active_pair_factors, ImaginaryAxisScreening};
use super::super::self_energy::FrequencyDependentSelfEnergy;
use super::super::self_energy_contour::ContourDeformationSelfEnergy;
use super::driver::G0W0GradientResult;
use super::factorised::{MoFactors, ThreeIndexSource};
use super::orbital_response::{
    rhf_relaxed_gradient, FittedIntegralAdjoint, IntegralAdjoint, MolecularOrbitalAdjoint,
};
use super::GwGradientOptions;

/// Poles closer than this to the contour take half their residue (as in the
/// forward code).
const ON_CONTOUR: f64 = 1.0e-10;

/// The forward contour-deformation quantities the reverse pass reads.
pub(crate) struct ContourForward<'a> {
    pub provider: &'a InCoreRiJk,
    pub window: OrbitalWindow,
    pub energies: Vec<f64>,
    pub static_shift: Vec<f64>,
    pub kohn_sham_exchange: Option<f64>,
    pub screening: ImaginaryAxisScreening,
    pub quadrature: ImaginaryQuadrature,
    /// `B_pq`, rows `p * n_active + q`.
    pub pair_factors: Array2<f64>,
    pub quasiparticle: Vec<f64>,
    /// Newton convergence per root; only the seeded roots must converge.
    pub converged: Vec<bool>,
}

/// Runs contour-deformation G0W0 exactly as the production driver does.
#[allow(clippy::too_many_arguments)]
pub(crate) fn contour_forward<'a>(
    provider: &'a InCoreRiJk,
    reference: &GwReference,
    window: &OrbitalWindow,
    static_shift: Vec<f64>,
    kohn_sham_exchange: Option<f64>,
    options: &GwOptions,
    quadrature_options: &ImaginaryQuadratureOptions,
    max_memory_mb: usize,
) -> Result<ContourForward<'a>> {
    ensure!(
        options.g0w0.broadening == 0.0,
        "the contour-deformation gradient needs zero broadening"
    );
    ensure!(
        options.g0w0.regularisation == super::super::self_energy::SelfEnergyRegularisation::None,
        "the contour-deformation gradient has no SRG regularisation"
    );
    ensure!(
        options.g0w0.quasiparticle.solver == QuasiparticleSolver::Newton,
        "the contour-deformation gradient needs Newton quasiparticle energies: the linearised \
         energy sits on the q = p residue discontinuity"
    );
    let screening = ImaginaryAxisScreening::with_memory_budget(
        provider,
        reference,
        &[window.clone(), window.clone()],
        max_memory_mb,
    )?;
    let quadrature = ImaginaryQuadrature::new(quadrature_options)?;
    let pair_factors =
        active_pair_factors(provider, &reference.coefficients[0], window, max_memory_mb)?;
    let self_energy = ContourDeformationSelfEnergy::new(
        &screening,
        &quadrature,
        &reference.orbital_energies[0],
        window,
        pair_factors.clone(),
        0.0,
    )?;
    let quasiparticle =
        solve_quasiparticle_equation(&self_energy, &static_shift, &options.g0w0.quasiparticle)?;
    let _ = self_energy.orbitals();
    Ok(ContourForward {
        provider,
        window: window.clone(),
        energies: reference.orbital_energies[0].clone(),
        static_shift,
        kohn_sham_exchange,
        screening,
        quadrature,
        pair_factors,
        converged: quasiparticle.converged,
        quasiparticle: quasiparticle.energies,
    })
}

#[inline]
fn imaginary_weight(gap: f64, frequency: f64) -> (f64, f64) {
    // f = D/(D^2+v^2), df/dD = (v^2 - D^2)/(D^2+v^2)^2.
    let denominator = gap * gap + frequency * frequency;
    (gap / denominator, (frequency * frequency - gap * gap) / (denominator * denominator))
}

#[inline]
fn real_weight(gap: f64, x: f64) -> (f64, f64, f64) {
    // f = D/(D^2-x^2): value, df/dD, df/dx.
    let denominator = gap * gap - x * x;
    (
        gap / denominator,
        -(gap * gap + x * x) / (denominator * denominator),
        2.0 * x * gap / (denominator * denominator),
    )
}

impl ContourForward<'_> {
    fn active(&self) -> usize {
        self.window.active_orbital_count()
    }

    fn energy(&self, local: usize) -> f64 {
        self.energies[self.window.active_orbitals().start + local]
    }

    fn factor(&self, p: usize, q: usize) -> ndarray::ArrayView1<'_, f64> {
        self.pair_factors.row(p * self.active() + q)
    }

    /// Crossed poles of `Sig_p(w)`: `(q, x_q, sign, share)`.
    fn residues(&self, frequency: f64) -> Vec<(usize, f64, f64, f64)> {
        let occupied = self.window.active_occupied_count();
        (0..self.active())
            .filter_map(|q| {
                let energy = self.energy(q);
                let crossing = if q < occupied { energy - frequency } else { frequency - energy };
                if crossing < -ON_CONTOUR {
                    return None;
                }
                let share = if crossing.abs() <= ON_CONTOUR { 0.5 } else { 1.0 };
                let sign = if q < occupied { -1.0 } else { 1.0 };
                Some((q, crossing.abs(), sign, share))
            })
            .collect()
    }

    /// `eps^-1 = 1 + Wc` at a real frequency.
    fn real_inverse(&self, x: f64) -> Result<Array2<f64>> {
        let mut inverse = self.screening.screened_interaction_real(x)?;
        for index in 0..inverse.nrows() {
            inverse[(index, index)] += 1.0;
        }
        Ok(inverse)
    }

    /// Exact `dSig_p/dw` at `w`.
    fn slope(
        &self,
        p: usize,
        frequency: f64,
        imaginary: &[(Array2<f64>, Array2<f64>)],
        statics: &Array2<f64>,
    ) -> Result<f64> {
        let mut slope = 0.0;
        for (k, (correlation, _)) in imaginary.iter().enumerate() {
            let nu = self.quadrature.frequencies[k];
            let weight = self.quadrature.weights[k];
            for q in 0..self.active() {
                let b = self.factor(p, q);
                let value = b.dot(&(correlation - statics).dot(&b));
                let (_, derivative) = imaginary_weight(frequency - self.energy(q), nu);
                slope -= weight * value * derivative / std::f64::consts::PI;
            }
        }
        let ov = self.screening.pair_factors(0);
        let gaps = self.screening.pair_gaps(0);
        for (q, x, sign, share) in self.residues(frequency) {
            let u = self.real_inverse(x)?.dot(&self.factor(p, q));
            let projections = ov.dot(&u);
            let mut d_value_dx = 0.0;
            for (r, gap) in gaps.iter().enumerate() {
                let (_, _, df_dx) = real_weight(*gap, x);
                d_value_dx += -4.0 * projections[r] * projections[r] * df_dx;
            }
            // x = eps_q - w (occupied, sign -1) or w - eps_q (virtual, +1).
            slope += sign * share * d_value_dx * sign;
        }
        Ok(slope)
    }

    /// Adjoints of `sum_p seed_p E_p`: reference energies, shift, and the
    /// whitened MO pair factors `[p, q, P]` over every orbital.
    pub(crate) fn adjoint(
        &self,
        seed: &[f64],
        orbitals: usize,
    ) -> Result<(Vec<f64>, Vec<f64>, Array3<f64>)> {
        let n = self.active();
        ensure!(seed.len() == n, "contour seed size");
        let start = self.window.active_orbitals().start;
        let occupied = self.window.active_occupied_count();
        let virtuals = n - occupied;
        let naux = self.screening.auxiliaries();
        let ov = self.screening.pair_factors(0);
        let gaps = self.screening.pair_gaps(0);
        let pi = std::f64::consts::PI;

        let mut energy_bar = vec![0.0; orbitals];
        let mut shift_bar = vec![0.0; n];
        let mut factor_bar = Array3::<f64>::zeros((orbitals, orbitals, naux));
        let mut ov_bar = Array2::<f64>::zeros(ov.dim());
        let mut gap_bar = vec![0.0; gaps.len()];

        // Imaginary nodes: (Wc, eps^-1).
        let mut imaginary = Vec::with_capacity(self.quadrature.len());
        for nu in &self.quadrature.frequencies {
            let correlation = self.screening.at_frequency(*nu)?.correlation;
            let mut inverse = correlation.clone();
            for index in 0..naux {
                inverse[(index, index)] += 1.0;
            }
            imaginary.push((correlation, inverse));
        }

        // The static node W(i0), subtracted inside the integral and added back
        // as -sgn(D) W~(0)/2.
        let static_correlation = self.screening.at_frequency(0.0)?.correlation;
        let mut static_inverse = static_correlation.clone();
        for index in 0..naux {
            static_inverse[(index, index)] += 1.0;
        }

        let active: Vec<usize> = (0..n).filter(|&p| seed[p] != 0.0).collect();
        for &p in &active {
            ensure!(
                self.converged[p],
                "contour-deformation Newton did not converge for seeded orbital {p}"
            );
        }
        let mut weights = vec![0.0; n];
        for &p in &active {
            let energy = self.quasiparticle[p];
            let slope = self.slope(p, energy, &imaginary, &static_correlation)?;
            weights[p] = seed[p] / (1.0 - slope);
            energy_bar[start + p] += weights[p];
            shift_bar[p] += weights[p];
        }

        // Imaginary-axis part: quadrature nodes plus the static node v = 0
        // with coefficient -sum_k c_k - sgn(D) w_p / 2.
        let mut static_coefficient = vec![vec![0.0; n]; n];
        let nodes = imaginary
            .iter()
            .enumerate()
            .map(|(k, (c, i))| (Some(k), c, i))
            .chain(std::iter::once((None, &static_correlation, &static_inverse)));
        for (node, correlation, inverse) in nodes {
            let nu = node.map_or(0.0, |k| self.quadrature.frequencies[k]);
            let mut wbar = Array2::<f64>::zeros((naux, naux));
            for &p in &active {
                let frequency = self.quasiparticle[p];
                for q in 0..n {
                    let b = self.factor(p, q);
                    let projected = correlation.dot(&b);
                    let gap = frequency - self.energy(q);
                    let c = match node {
                        Some(k) => {
                            let weight = self.quadrature.weights[k];
                            let (g, dg) = imaginary_weight(gap, nu);
                            let value = b.dot(&projected);
                            let static_value = b.dot(&static_correlation.dot(&b));
                            // D = w - eps_q; the subtracted integrand.
                            energy_bar[start + q] +=
                                weight * weights[p] * (value - static_value) * dg / pi;
                            let c = -weight * weights[p] * g / pi;
                            static_coefficient[p][q] -= c;
                            c
                        }
                        None => {
                            let sign = if gap > 0.0 {
                                1.0
                            } else if gap < 0.0 {
                                -1.0
                            } else {
                                0.0
                            };
                            static_coefficient[p][q] - 0.5 * sign * weights[p]
                        }
                    };
                    let mut target = factor_bar.slice_mut(s![start + p, start + q, ..]);
                    target.scaled_add(2.0 * c, &projected);
                    let column = b.to_owned().insert_axis(Axis(1));
                    wbar.scaled_add(c, &column.dot(&column.t()));
                }
            }
            let chibar = inverse.dot(&wbar).dot(inverse);
            let projected = ov.dot(&chibar);
            for (r, gap) in gaps.iter().enumerate() {
                let (f, df) = imaginary_weight(*gap, nu);
                let quadratic = projected.row(r).dot(&ov.row(r));
                ov_bar.row_mut(r).scaled_add(-8.0 * f, &projected.row(r));
                gap_bar[r] += -4.0 * quadratic * df;
            }
        }

        // Residues: rank one per crossed pole.
        for &p in &active {
            let frequency = self.quasiparticle[p];
            for (q, x, sign, share) in self.residues(frequency) {
                let b = self.factor(p, q);
                let inverse = self.real_inverse(x)?;
                let mut correlation = inverse.clone();
                for index in 0..naux {
                    correlation[(index, index)] -= 1.0;
                }
                let c = weights[p] * sign * share;
                let mut target = factor_bar.slice_mut(s![start + p, start + q, ..]);
                target.scaled_add(2.0 * c, &correlation.dot(&b));
                let u = inverse.dot(&b);
                let projections = ov.dot(&u);
                let mut x_bar = 0.0;
                for (r, gap) in gaps.iter().enumerate() {
                    let (f, df_dgap, df_dx) = real_weight(*gap, x);
                    let t = projections[r];
                    ov_bar.row_mut(r).scaled_add(-8.0 * f * c * t, &u);
                    gap_bar[r] += -4.0 * c * t * t * df_dgap;
                    x_bar += -4.0 * c * t * t * df_dx;
                }
                // x = eps_q - w (occupied) or w - eps_q (virtual).
                energy_bar[start + q] += if q < occupied { x_bar } else { -x_bar };
            }
        }

        // Occupied-virtual factors and gaps onto global orbitals.
        for i in 0..occupied {
            for a in 0..virtuals {
                let r = i * virtuals + a;
                let mut target = factor_bar.slice_mut(s![start + i, start + occupied + a, ..]);
                target += &ov_bar.row(r);
                energy_bar[start + occupied + a] += gap_bar[r];
                energy_bar[start + i] -= gap_bar[r];
            }
        }
        Ok((energy_bar, shift_bar, factor_bar))
    }
}

/// `Tbar = Bbar W^T`, `Vbar = -1/2 W (B^T Bbar) W^T` for `B = T W`,
/// `W = L^-T` (Cholesky metric).
pub(crate) fn whitened_to_raw_adjoint(
    provider: &InCoreRiJk,
    whitened: &Array3<f64>,
    whitened_bar: &Array3<f64>,
) -> Result<(Array3<f64>, Array2<f64>)> {
    let (n, _, rank) = whitened.dim();
    let flat = |tensor: &Array3<f64>| -> Result<Array2<f64>> {
        tensor
            .view()
            .into_shape((n * n, rank))
            .map(|view| view.to_owned())
            .map_err(|error| anyhow!("factor reshape: {error}"))
    };
    let b = flat(whitened)?;
    let b_bar = flat(whitened_bar)?;
    let t_bar = provider.metric.solve_from_whitened_rhs(b_bar.t().to_owned())?.t().to_owned();
    let y = b.t().dot(&b_bar);
    let z = provider.metric.solve_from_whitened_rhs(y)?;
    let v_bar = provider.metric.solve_from_whitened_rhs(z.t().to_owned())?.t().to_owned() * -0.5;
    let t_bar = t_bar
        .into_shape((n, n, rank))
        .map_err(|error| anyhow!("adjoint reshape: {error}"))?;
    Ok((t_bar, v_bar))
}

/// Builds the MO-level adjoint from the contour reverse pass.
pub(crate) fn contour_molecular_orbital_adjoint<'a>(
    forward: &ContourForward<'a>,
    factors: &MoFactors,
    seed: &[f64],
) -> Result<MolecularOrbitalAdjoint<'a>> {
    let orbitals = forward.energies.len();
    let (energy_bar, shift_bar, factor_bar) = forward.adjoint(seed, orbitals)?;
    let (three_center, metric) =
        whitened_to_raw_adjoint(forward.provider, &factors.whitened, &factor_bar)?;
    let mut total = MolecularOrbitalAdjoint {
        orbital_energies: energy_bar,
        xc_potential: vec![0.0; orbitals],
        exchange_self_energy: vec![0.0; orbitals],
        integrals: IntegralAdjoint::Fitted(FittedIntegralAdjoint {
            source: ThreeIndexSource::Ri(forward.provider),
            raw: factors.raw.clone(),
            three_center,
            metric,
        }),
        exchange_only_energy: 0.0,
    };
    if let Some(exact_exchange) = forward.kohn_sham_exchange {
        let start = forward.window.active_orbitals().start;
        for (p, bar) in shift_bar.iter().enumerate() {
            total.xc_potential[start + p] -= bar;
            total.exchange_self_energy[start + p] += (1.0 - exact_exchange) * bar;
        }
    }
    Ok(total)
}

/// Analytic gradient of `sum_p seed_p E_p` for contour-deformation G0W0@RHF
/// (RI), Newton quasiparticle energies, fixed quadrature.
pub fn closed_shell_g0w0_contour_gradient(
    molecule: &mut Molecule,
    reference: &RhfResult,
    provider: &InCoreRiJk,
    gw: &GwOptions,
    quadrature: &ImaginaryQuadratureOptions,
    seed: &[f64],
    options: &GwGradientOptions,
) -> Result<G0W0GradientResult> {
    let gw_reference = reference_from_restricted_hartree_fock(reference)?;
    let window = window_for(reference, gw)?;
    let shift = vec![0.0; window.active_orbital_count()];
    let forward = contour_forward(
        provider,
        &gw_reference,
        &window,
        shift,
        None,
        gw,
        quadrature,
        options.max_memory_mb,
    )?;
    let factors = ThreeIndexSource::Ri(provider)
        .mo_factors(&reference.molecular_orbitals, options.max_memory_mb)?;
    let adjoint = contour_molecular_orbital_adjoint(&forward, &factors, seed)?;
    let relaxation = rhf_relaxed_gradient(molecule, reference, &adjoint, options)?;
    if seed.len() != forward.quasiparticle.len() {
        bail!("seed size");
    }
    Ok(G0W0GradientResult {
        objective: seed.iter().zip(&forward.quasiparticle).map(|(s, e)| s * e).sum(),
        quasiparticle_energies: forward.quasiparticle.clone(),
        gradient: relaxation.gradient.clone(),
        relaxation,
    })
}
