//! Spectra for two harmonic minima. Raman tensors and the absorption
//! band share the same excited vibrational ladder. Population only enters
//! the separate time correlation calculation, never the cold stick sum.

use super::modes::Modes;
use super::{Calculation, Excitation, Molecule, SpectroscopyOptions, SpectroscopyResult};
use crate::engine::{
    geometry::set_coords, BandSolver, ModeMixing, OpticalBand, SpectralLine, StokesLine, Task,
};
use crate::normalmode::raman_activity::{
    polarizability_derivatives_along_modes, raman_activities, RamanActivity,
};
use crate::normalmode::vibronic::{
    correlation_profile, duschinsky, optical_lines, resonance_raman, BandKind, CorrelationOptions,
    Coverage, HarmonicMap, OpticalMoment,
};
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

/// Static α_ab = ∂μ_a/∂F_b, in atomic units. No geometry relaxation in
/// the applied field. A Cartesian derivative at fixed nuclei includes the
/// electronic SCF response. Compare the reciprocal elements before their
/// symmetric average so that a poorly converged field solve is visible.
fn polarizability(job: &Calculation, m: &Molecule, h: f64) -> Result<[[f64; 3]; 3]> {
    let mut alpha = [[0.; 3]; 3];
    for axis in 0..3 {
        let field = |e: f64| -> Result<[f64; 3]> {
            let mut probe = m.clone();
            probe.method.elec_field[axis] = e;
            job.single(&mut probe, Task::Energy)?
                .dipole_au
                .context("missing finite-field dipole")
        };
        let (p, q) = (field(h)?, field(-h)?);
        for a in 0..3 {
            alpha[a][axis] = (p[a] - q[a]) / (2. * h);
        }
    }
    let scale = alpha.iter().flatten().map(|x| x.abs()).fold(1., f64::max);
    ensure!(
        alpha.iter().flatten().all(|x| x.is_finite())
            && alpha.iter().enumerate().all(|(i, r)| r[i] > 0.),
        "invalid electric-field response in static Raman"
    );
    for i in 0..3 {
        for j in 0..i {
            ensure!(
                (alpha[i][j] - alpha[j][i]).abs() < 1e-5 * scale,
                "asymmetric static polarizability, check SCF convergence and field_au"
            );
            alpha[i][j] = 0.5 * (alpha[i][j] + alpha[j][i]);
            alpha[j][i] = alpha[i][j];
        }
    }
    Ok(alpha)
}

/// Differentiate the polarizability directly along each positive ground
/// normal mode. There is no need to evaluate derivatives along discarded
/// rigid translations and rotations. The Placzek invariants have units of
/// Å⁴/amu and contain no extra Stokes frequency or laser power.
pub(super) fn static_raman(
    g: &Calculation,
    m: &Molecule,
    modes: &Modes,
    o: &SpectroscopyOptions,
) -> Result<Vec<RamanActivity>> {
    let mut job = g.clone();
    job.task = Task::Energy;
    job.control.dipole = true;
    let ids = &modes.raw.positive_indices;
    let deriv = polarizability_derivatives_along_modes(
        m.xyz.as_flattened(),
        &modes.raw.modes,
        ids,
        o.mode_step_au,
        |coords| {
            let mut trial = m.clone();
            set_coords(&mut trial, coords)?;
            polarizability(&job, &trial, o.field_au)
        },
    )?;
    raman_activities(&deriv, &modes.cm, ids)
}

/// Match by projected modes, including the mass-weighted rigid rotation
/// of the two Cartesian frames. Rows describe the excited surface and
/// columns describe the ground surface. Keep the actual overlap matrix
/// even if projection has reduced a singular value.
pub(super) fn harmonic_map(
    ground: &Modes,
    excited: &Modes,
    a: &Molecule,
    b: &Molecule,
    res: &mut SpectroscopyResult,
) -> Result<HarmonicMap> {
    let d = duschinsky(
        &excited.raw.modes,
        &excited.cm,
        b.xyz.as_flattened(),
        &ground.raw.modes,
        &ground.cm,
        a.xyz.as_flattened(),
        &a.mass,
        &excited.raw.positive_indices,
        &ground.raw.positive_indices,
    )?;
    let map = HarmonicMap::from_duschinsky(&d)?;
    res.duschinsky = Some(ModeMixing {
        matrix: crate::engine::results::rows(&d.rotation),
        displacement: d.displacement,
        singular_values: map.singular_values.clone(),
        origin_fc: map.origin_amplitude.powi(2),
    });
    Ok(map)
}

/// Use the transition moment at the initial minimum for each direction.
/// Absorption is expanded at R0 and fluorescence at RI. Their electronic
/// phases are independent, but the constant and slope in *one* expansion
/// must share the same phase to reproduce destructive interference.
pub(super) struct BandCalculation<'a> {
    pub map: &'a HarmonicMap,
    pub origin: f64,
    pub options: &'a SpectroscopyOptions,
}

/// A single directional band, optionally accompanied by Stokes lines from
/// the absorption ladder. Replay and electronic jobs use the same recurrence.
pub(super) struct ComputedBand {
    pub band: OpticalBand,
    pub raman: Vec<StokesLine>,
    pub coverage: Option<Coverage>,
}

impl BandCalculation<'_> {
    pub fn evaluate(
        &self,
        kind: BandKind,
        modes: &Modes,
        transition: &Excitation,
        j: Option<&Array2<f64>>,
        res: &mut SpectroscopyResult,
        warnings: &mut Vec<String>,
    ) -> Result<()> {
        let output = self.spectrum(
            kind,
            transition.transition_dipole_au,
            j.map(|x| modes.slopes(x)),
            warnings,
        )?;
        match kind {
            BandKind::Absorption => {
                res.absorption = Some(output.band);
                res.resonance_raman = output.raman;
                res.intermediate_coverage = output.coverage;
            }
            BandKind::Emission => res.emission = Some(output.band),
        }
        Ok(())
    }

    /// The dipole is in atomic units and the optional derivatives use
    /// dimensionless initial normal coordinates in exactly the map order.
    pub(super) fn spectrum(
        &self,
        kind: BandKind,
        dipole: [f64; 3],
        derivatives: Option<Vec<[f64; 3]>>,
        warnings: &mut Vec<String>,
    ) -> Result<ComputedBand> {
        let o = self.options;
        let mut raman = Vec::new();
        let mut intermediate_coverage = None;
        let moment = OpticalMoment::Electric {
            dipole,
            derivatives: derivatives.as_deref(),
        };
        let mut sticks = Vec::new();
        let mut sum = None;
        if o.solver != BandSolver::Correlation {
            let series = self.map.progression(kind, o.max_quanta, o.max_states)?;
            let strength = optical_lines(&series, self.origin, moment, |quanta, optical| {
                if optical.energy > 0. {
                    sticks.push(SpectralLine {
                        final_quanta: quanta.iter().map(|n| n + 1).collect(),
                        optical,
                    });
                }
                Ok(())
            })?;
            let incomplete = strength.coverage.probability < 0.999
                || strength.dipole_squared < 0.999 * strength.closure
                || strength
                    .complete_oscillator_strength
                    .is_some_and(|f| strength.observable < 0.999 * f);
            if incomplete
                && strength
                    .missing_rate_bound
                    .is_none_or(|b| b > 0.001 * strength.observable)
            {
                warnings.push(format!("Incomplete {kind:?} progression at {} total quanta. Increase max_quanta and check intensity convergence.",o.max_quanta));
            }
            sum = Some(strength);
            if kind == BandKind::Absorption && !o.laser_ev.is_empty() {
                let (lines, coverage) = resonance_raman(
                    &series,
                    self.origin,
                    moment,
                    &o.laser_ev,
                    o.hwhm_ev.context("missing half-width")?,
                )?;
                let bound = lines.iter().map(|x| x.truncation_bound).sum::<f64>();
                let total = lines.iter().map(|x| x.total).sum::<f64>();
                if coverage.probability < 0.999
                    || coverage.first_probability.iter().any(|&x| x < 0.999)
                    || bound > 0.001 * total
                {
                    warnings.push("Truncated Raman intermediate ladder. Check max_quanta convergence at each laser energy.".into());
                }
                intermediate_coverage = Some(coverage);
                raman = lines
                    .into_iter()
                    .map(|x| StokesLine {
                        mode: x.mode + 1,
                        shift_cm1: x.shift_cm1,
                        laser_ev: x.laser_ev,
                        scattered_ev: x.scattered_ev,
                        tensor_au: x.tensor.map(|r| r.map(|z| [z.re, z.im])),
                        total: x.total,
                        parallel: x.parallel,
                        perpendicular: x.perpendicular,
                        condon: x.condon,
                        truncation_bound: x.truncation_bound,
                    })
                    .collect();
            }
        }
        let profile = if o.solver != BandSolver::Sticks {
            Some(
                correlation_profile(
                    self.map,
                    kind,
                    self.origin,
                    moment,
                    CorrelationOptions {
                        temperature_k: o.temperature_k,
                        sigma_cm1: o.gaussian_cm1,
                        half_span_cm1: o.half_span_cm1,
                    },
                )
                .with_context(|| format!("{kind:?} correlation profile"))?,
            )
        } else {
            None
        };
        Ok(ComputedBand {
            band: OpticalBand {
                transition_dipole_au: dipole,
                derivatives_au: derivatives,
                sticks,
                sum,
                profile,
            },
            raman,
            coverage: intermediate_coverage,
        })
    }
}

/// Contract the analytic Cartesian polarizability derivative with the
/// ground-state mass-normalized mode vectors. No frequency rescaling.
pub(super) fn project_raman(modes: &Modes, jac: &[[[f64; 3]; 3]]) -> Result<Vec<RamanActivity>> {
    anyhow::ensure!(
        jac.len() == modes.raw.modes.nrows(),
        "invalid Raman response dimensions"
    );
    let ids = &modes.raw.positive_indices;
    let d = ids
        .iter()
        .map(|&k| {
            std::array::from_fn(|a| {
                std::array::from_fn(|b| {
                    jac.iter()
                        .enumerate()
                        .map(|(i, j)| modes.raw.modes[(i, k)] * j[a][b])
                        .sum::<f64>()
                })
            })
        })
        .collect::<Vec<_>>();
    raman_activities(&d, &modes.cm, ids)
}
