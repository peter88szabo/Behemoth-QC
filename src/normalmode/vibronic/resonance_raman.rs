//! Single-electronic-state Kramers–Heisenberg–Dirac sum. Both optical
//! vertices include all vibrational spectator modes. The incoming level
//! is the ground vibrational vacuum, the outgoing levels its Stokes
//! fundamentals. See Baiardi, Bloino and Barone, A general time-dependent
//! route to Resonance-Raman spectroscopy, PMCID PMC4608049. We evaluate
//! the discrete frequency-domain sum with a user-specified linewidth.
use super::{spectroscopy::linear, BandKind, Coverage, OpticalMoment, Progression, CM1_TO_AU};
use crate::numeric::complex_linalg::Complex;
use anyhow::{ensure, Result};
#[cfg(test)]
use std::f64::consts::FRAC_1_SQRT_2;

const EV: f64 = 27.211_386_245_988;
type Tensor = [[Complex; 3]; 3];

/// Orientationally averaged, relative intensities for linear excitation
/// and right-angle detection. The common constant is omitted. Tensors
/// in atomic units are indexed [scattered][incident]. Each fundamental
/// already contains its oscillator matrix element, so there is no
/// additional division by the frequency of the vibration.
#[derive(Clone, Debug)]
pub struct RamanLine {
    pub mode: usize,
    pub shift_cm1: f64,
    pub laser_ev: f64,
    pub scattered_ev: f64,
    pub tensor: Tensor,
    pub parallel: f64,
    pub perpendicular: f64,
    pub condon: f64,
    pub total: f64,
    /// Absolute upper bound on the error in total from truncating the
    /// harmonic intermediate ladder (same relative units as total).
    pub truncation_bound: f64,
}

/// Exact isotropic averages of |u^T T u|² and |v^T T u|²,
/// with unit u and v perpendicular. A complex, possibly asymmetric
/// tensor can occur for different incoming and outgoing transitions.
pub(super) fn isotropic(t: &Tensor) -> (f64, f64) {
    let mean = (t[0][0] + t[1][1] + t[2][2]) / 3.;
    let (mut sym, mut anti) = (0., 0.);
    for i in 0..3 {
        for j in 0..3 {
            let diag = if i == j { mean } else { Complex::default() };
            sym += ((t[i][j] + t[j][i]) * 0.5 - diag).norm_sqr();
            anti += ((t[i][j] - t[j][i]) * 0.5).norm_sqr();
        }
    }
    (mean.norm_sqr() + 2. * sym / 15., sym / 10. + anti / 6.)
}

/// Accumulate the two time orders of one intermediate level before
/// squaring. w is its energy above the ground vibrational vacuum, and
/// L and S are incident and scattered photon energies, all in hartree.
/// The damping has opposite signs in the retarded denominators.
fn add(t: &mut Tensor, input: [f64; 3], output: [f64; 3], w: f64, l: f64, s: f64, gamma: f64) {
    let plus = Complex::new(w - l, -gamma).inv();
    let minus = Complex::new(w + s, gamma).inv();
    for a in 0..3 {
        for b in 0..3 {
            t[a][b] += plus * (output[a] * input[b]) + minus * (output[b] * input[a]);
        }
    }
}

/// Compute a coherent progression for an isolated, spin-allowed
/// electronic state. At nonzero slope the total includes both linear
/// terms and the product of the linear vertices. Condon and total
/// tensors are independently summed. A squared dipole or a rate alone
/// lacks the phase and polarization information required by KHD.
pub fn resonance_raman(
    p: &Progression<'_>,
    origin_eh: f64,
    moment: OpticalMoment<'_>,
    lasers_ev: &[f64],
    hwhm_ev: f64,
) -> Result<(Vec<RamanLine>, Coverage)> {
    ensure!(
        p.kind() == BandKind::Absorption,
        "the KHD intermediate ladder must use the excited modes"
    );
    let modes = p.initial_cm1();
    let d = modes.len();
    moment.check(d)?;
    let OpticalMoment::Electric {
        dipole,
        derivatives,
    } = moment
    else {
        anyhow::bail!("KHD needs a signed, spin-allowed transition dipole")
    };
    ensure!(
        origin_eh.is_finite() && origin_eh > 0. && hwhm_ev.is_finite() && hwhm_ev > 0.,
        "provide a positive 0-0 energy and a positive Raman Lorentzian HWHM"
    );
    ensure!(
        !lasers_ev.is_empty()
            && lasers_ev.len() <= 256
            && lasers_ev
                .iter()
                .all(|l| l.is_finite() && *l > 0. && modes.iter().any(|w| w * CM1_TO_AU * EV < *l)),
        "provide 1..256 positive laser energies in eV permitting a Stokes line"
    );
    let mut total = vec![Tensor::default(); d * lasers_ev.len()];
    let mut condon = total.clone();
    let mut outgoing = vec![[0.; 3]; d];
    let mut projection = derivatives.map(|s| p.project_ht(s));
    let norm2 = |v: [f64; 3]| v.into_iter().map(|x| x * x).sum::<f64>();
    let mut wi = 0.;
    let mut wo = vec![0.; d];
    let coverage = p.visit(true, |v, e, f, first| {
        let incoming = dipole.map(|x| x * f);
        let b = linear(first, derivatives);
        let mixed = std::array::from_fn(|i| incoming[i] + b[i]);
        for (k, o) in outgoing.iter_mut().enumerate() {
            *o = dipole.map(|x| x * first[k]);
        }
        if let Some(h) = &mut projection {
            p.outgoing_ht(v, b, h, &mut outgoing);
        }
        wi += norm2(mixed);
        for (w, o) in wo.iter_mut().zip(&outgoing) {
            *w += norm2(*o);
        }
        for (i, &laser) in lasers_ev.iter().enumerate() {
            let l = laser / EV;
            for k in 0..d {
                let s = l - modes[k] * CM1_TO_AU;
                if s <= 0. {
                    continue;
                }
                let at = i * d + k;
                add(
                    &mut total[at],
                    mixed,
                    outgoing[k],
                    origin_eh + e,
                    l,
                    s,
                    hwhm_ev / EV,
                );
                if derivatives.is_some() {
                    add(
                        &mut condon[at],
                        incoming,
                        dipole.map(|x| x * first[k]),
                        origin_eh + e,
                        l,
                        s,
                        hwhm_ev / EV,
                    );
                }
            }
        }
        Ok(())
    })?;
    // For omitted states E>=cut, split off the largest possible
    // resolvent in each time order and apply Cauchy-Schwarz to the
    // residual dipole strengths. A fundamental in mode k has
    // <x_k²>=3/2, so the outgoing closure exceeds the incoming
    // closure by |dμ/dx_k|². The factor 1/3 bounds the orientational
    // intensity quadratic form in Frobenius norm. This bounds each
    // absolute intensity error even for destructive interference.
    let cut = origin_eh
        + (p.max_quanta() + 1) as f64
            * CM1_TO_AU
            * p.frequencies_cm1()
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
    let all = moment.closure();
    ensure!(
        wi <= all * (1. + 1e-7) + 1e-20,
        "KHD incident vertex failed closure"
    );
    let mut lines = Vec::new();
    for (i, &laser) in lasers_ev.iter().enumerate() {
        for (k, &w) in modes.iter().enumerate() {
            let s = laser / EV - w * CM1_TO_AU;
            if s <= 0. {
                continue;
            }
            let at = i * d + k;
            let tensor = total[at];
            let (para, perp) = isotropic(&tensor);
            let scale = laser / EV * s.powi(3);
            let (ca, cb) = if derivatives.is_some() {
                isotropic(&condon[at])
            } else {
                (para, perp)
            };
            ensure!(
                ((para + perp + ca + cb) * scale).is_finite(),
                "nonfinite Raman intensity"
            );
            let final_all = all + derivatives.map_or(0., |s| norm2(s[k]));
            ensure!(
                wo[k] <= final_all * (1. + 1e-7) + 1e-20,
                "KHD scattered vertex failed closure for mode {}",
                k + 1
            );
            let resolvent = |gap: f64| 1. / gap.max(0.).hypot(hwhm_ev / EV);
            let missing = ((all - wi).max(0.) * (final_all - wo[k]).max(0.) * scale / 3.).sqrt()
                * (resolvent(cut - laser / EV) + resolvent(cut + s));
            let truncation_bound = missing * (2. * ((para + perp) * scale).sqrt() + missing);
            ensure!(
                truncation_bound.is_finite(),
                "nonfinite Raman truncation bound"
            );
            lines.push(RamanLine {
                truncation_bound,
                mode: k,
                shift_cm1: w,
                laser_ev: laser,
                scattered_ev: s * EV,
                tensor,
                parallel: scale * para,
                perpendicular: scale * perp,
                condon: scale * (ca + cb),
                total: scale * (para + perp),
            });
        }
    }
    Ok((lines, coverage))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::normalmode::vibronic::{harmonic_tests::model, HarmonicMap};
    use ndarray::array;

    /// A pure HT fundamental at zero displacement has only two
    /// intermediate levels. Compare both complex denominators directly.
    #[test]
    fn zero_shift_ht_fundamental() {
        let map =
            HarmonicMap::from_duschinsky(&model(array![[1.]], vec![0.], vec![1550.], vec![1550.]))
                .unwrap();
        let p = map.progression(BandKind::Absorption, 4, 10).unwrap();
        let origin = 0.15;
        let l = 0.148;
        let gamma = 0.002;
        let moment = OpticalMoment::Electric {
            dipole: [1., 0., 0.],
            derivatives: Some(&[[0.4, 0., 0.]]),
        };
        let (lines, _) = resonance_raman(&p, origin, moment, &[l * EV], gamma * EV).unwrap();
        let line = &lines[0];
        let f = 1550. * CM1_TO_AU;
        let mut a = Complex::default();
        for energy in [origin, origin + f] {
            a += 0.4
                * FRAC_1_SQRT_2
                * (Complex::new(energy - l, -gamma).inv()
                    + Complex::new(energy + l - f, gamma).inv());
        }
        assert!((line.tensor[0][0] - a).norm() < 1e-10);
        assert!(line.total > 0. && line.condon < 1e-24);
        assert!((line.perpendicular / line.parallel - 1. / 3.).abs() < 1e-12);
        assert!(resonance_raman(&p, origin, moment, &[l * EV], 0.).is_err());
    }
}
