//! Zero-temperature electric-dipole spectra of isolated electronic states.
//! The electronic transition operator belongs to the initial minimum.
//! A permanent dipole derivative used for infrared spectra is inadmissible.
use super::LIGHT_SPEED_AU;
use super::{BandKind, Coverage, Progression};
use anyhow::{ensure, Result};
use std::f64::consts::FRAC_1_SQRT_2;

const TIME_S: f64 = 2.418_884_326_586_4e-17;

/// One signed dipole vector and its optional derivatives in initial modes.
pub(super) type Component = ([f64; 3], Option<Vec<[f64; 3]>>);

impl OpticalMoment<'_> {
    pub(super) fn components(self, n: usize) -> Result<Vec<Component>> {
        self.check(n)?;
        return Ok(vec![match self {
            Self::Electric {
                dipole,
                derivatives,
            } => (dipole, derivatives.map(<[_]>::to_vec)),
            Self::CondonStrength(weight) => ([weight.sqrt(), 0., 0.], None),
        }]);
    }
}

/// At an isolated spin-free transition use the signed length-gauge
/// dipole and optionally its Cartesian vector derivatives with respect
/// to dimensionless initial coordinates. For Condon intensities a
/// scalar dipole strength in atomic units is also sufficient.
#[derive(Clone, Copy, Debug)]
pub enum OpticalMoment<'a> {
    Electric {
        dipole: [f64; 3],
        derivatives: Option<&'a [[f64; 3]]>,
    },
    CondonStrength(f64),
}

impl OpticalMoment<'_> {
    /// Reject mismatched mode sets and ill-conditioned matrix elements.
    pub(super) fn check(&self, n: usize) -> Result<()> {
        match *self {
            Self::Electric {
                dipole,
                derivatives,
            } => {
                ensure!(
                    dipole.iter().all(|v| v.is_finite()),
                    "nonfinite transition dipole"
                );
                if let Some(d) = derivatives {
                    ensure!(
                        d.len() == n && d.iter().flatten().all(|v| v.is_finite()),
                        "invalid transition dipole derivatives for {n} modes"
                    );
                }
            }
            Self::CondonStrength(s) => {
                ensure!(s.is_finite() && s >= 0., "invalid group line strength")
            }
        }
        Ok(())
    }

    /// Total dipole weight under a complete sum over final vibrations.
    /// <0|x_i x_j|0> = δ_ij / 2 in dimensionless initial coordinates.
    pub fn closure(&self) -> f64 {
        match *self {
            Self::Electric {
                dipole,
                derivatives,
            } => {
                dipole.iter().map(|x| x * x).sum::<f64>()
                    + 0.5
                        * derivatives
                            .unwrap_or_default()
                            .iter()
                            .flatten()
                            .map(|x| x * x)
                            .sum::<f64>()
            }
            Self::CondonStrength(s) => s,
        }
    }
}

/// Coordinate-linear part of the one-photon transition amplitude.
/// The phases of dμ and the equilibrium dipole must be consistent.
pub(super) fn linear(first: &[f64], derivatives: Option<&[[f64; 3]]>) -> [f64; 3] {
    match derivatives {
        None => [0.; 3],
        Some(d) => std::array::from_fn(|a| {
            FRAC_1_SQRT_2 * first.iter().zip(d).map(|(f, v)| f * v[a]).sum::<f64>()
        }),
    }
}

/// All terms are squared electric dipoles (au) except the photon
/// energy (hartree), FC probability and the last field. The latter is
/// dimensionless f for absorption and a vacuum Einstein A in s⁻¹ for
/// emission. Negative photon energies have zero optical weight.
#[derive(Clone, Copy, Debug)]
#[derive(serde::Serialize)]
pub struct VibronicLine {
    pub energy: f64,
    pub fc: f64,
    pub condon: f64,
    pub ht: f64,
    pub interference: f64,
    pub strength: f64,
    pub observable: f64,
}

/// Report discarded overlap and nonphysical regions separately.
#[derive(Clone, Debug)]
#[derive(serde::Serialize)]
pub struct OpticalSum {
    pub coverage: Coverage,
    pub dipole_squared: f64,
    pub closure: f64,
    pub closed_probability: f64,
    /// For emission, every absent state has at least (Q+1) min(w)
    /// vibrational energy. The residual of dipole closure times the
    /// largest possible photon factor bounds all omitted A coefficients.
    /// No analogous finite upper frequency follows for absorption.
    /// Infinite-ladder sum of absorption oscillator strengths.
    pub complete_oscillator_strength: Option<f64>,
    pub missing_rate_bound: Option<f64>,
    pub observable: f64,
}

/// Construct a complete, unbroadened series up to the requested cutoff.
/// Frequencies on the final electronic surface locate each line. Keep
/// destructive interference by summing amplitudes before squaring.
pub fn optical_lines<F>(
    p: &Progression<'_>,
    origin_eh: f64,
    moment: OpticalMoment<'_>,
    mut sink: F,
) -> Result<OpticalSum>
where
    F: FnMut(&[usize], VibronicLine) -> Result<()>,
{
    ensure!(
        origin_eh > 0. && origin_eh.is_finite(),
        "invalid 0-0 energy"
    );
    let components = moment.components(p.frequencies_cm1().len())?;
    let use_first = components.iter().any(|c| c.1.is_some());
    let (mut dipole_squared, mut closed_probability, mut observable) = (0., 0., 0.);
    let coverage = p.visit(use_first, |list, e, f, first| {
        let energy = match p.kind() {
            BandKind::Absorption => origin_eh + e,
            BandKind::Emission => origin_eh - e,
        };
        let fc = f * f;
        let mut condon = 0.;
        let mut ht = 0.;
        let mut interference = 0.;
        let mut strength = 0.;
        for (dipole, derivatives) in &components {
            let a = dipole.map(|x| x * f);
            let b = linear(first, derivatives.as_deref());
            for k in 0..3 {
                condon += a[k] * a[k];
                ht += b[k] * b[k];
                interference += 2. * a[k] * b[k];
                strength += (a[k] + b[k]).powi(2);
            }
        }
        let w = energy.max(0.);
        let weight = match p.kind() {
            BandKind::Absorption => (2. / 3.) * w * strength,
            BandKind::Emission => 4. / (3. * TIME_S) * (w / LIGHT_SPEED_AU).powi(3) * strength,
        };
        if energy <= 0. {
            closed_probability += fc;
        }
        dipole_squared += strength;
        observable += weight;
        sink(
            list,
            VibronicLine {
                energy,
                fc,
                condon,
                ht,
                interference,
                strength,
                observable: weight,
            },
        )
    })?;
    let closure = moment.closure();
    ensure!(
        dipole_squared <= closure * (1. + 1e-7) + 1e-20 && observable.is_finite(),
        "optical sum failed closure"
    );
    let missing_rate_bound = (p.kind() == BandKind::Emission).then(|| {
        let min = p
            .frequencies_cm1()
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
            * super::CM1_TO_AU;
        let photon = (origin_eh - min * (p.max_quanta() + 1) as f64).max(0.);
        (closure - dipole_squared).max(0.) * 4. / (3. * TIME_S) * (photon / LIGHT_SPEED_AU).powi(3)
    });
    let complete_oscillator_strength = if p.kind() == BandKind::Absorption {
        let full = components
            .iter()
            .map(|(mu, slopes)| p.complete_absorption(origin_eh, *mu, slopes.as_deref()))
            .sum::<f64>();
        ensure!(
            full.is_finite() && observable <= full * (1. + 1e-7) + 1e-20,
            "absorption exceeds the harmonic oscillator-strength sum"
        );
        Some(full)
    } else {
        None
    };
    Ok(OpticalSum {
        complete_oscillator_strength,
        missing_rate_bound,
        coverage,
        dipole_squared,
        closure,
        closed_probability,
        observable,
    })
}
