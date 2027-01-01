//! Thermal harmonic dipole and momentum autocorrelations without a vibrational cutoff.
//!
//! The time-domain construction is equivalent to integrating the two
//! harmonic propagators in de Souza et al., JCP 148, 034104 (2018),
//! doi:10.1063/1.5010895 and JCTC 15, 1896 (2019), Sec. 2.2,
//! doi:10.1021/acs.jctc.8b00841. We evaluate the Gaussian in coherent
//! states, starting from the signed generating function used for the
//! independent stick sum. No cot(omega t) singularities, explicit inverse,
//! numerical phase unwrapping or time-discretized nuclear trajectories.
//!
//! With zero-point energies in the electronic origin, the Fourier
//! variable is final minus initial vibrational energy. The initial density
//! matrix is canonical *within one electronic term*. A triplet strength
//! includes its specified magnetic population average separately.

use super::{BandKind, HarmonicMap, OpticalMoment, CM1_TO_AU};
use crate::numeric::complex_linalg::Complex as C;
use anyhow::{ensure, Result};
use ndarray::Array2;
use std::f64::consts::FRAC_1_SQRT_2;

const KB_EH_K: f64 = 3.166_811_563_455_607e-6;

/// Matrix element generator for an electric dipole or a Condon spin
/// strength, all components real. The phase convention is
/// C(t)=sum_ij p_i |M_ji|^2 exp[-i (epsilon_j-epsilon_i) t].
/// Frequencies in cm^-1, t in reciprocal wavenumber (angular convention).
/// Construct one per band. The two bands have different thermal ensembles.
pub(super) struct Correlation {
    h: Array2<f64>,
    l: Vec<f64>,
    energy: Vec<f64>,
    log_r: Vec<f64>,
    log_normalization: f64,
    vertices: Vec<Channel>,
    pub(super) closure: f64,
}

/// One vector channel of a real factorization of the transition Gram matrix.
struct Channel {
    constant: [f64; 3],
    slope: Vec<[f64; 3]>,
}

/// Per-worker scratch for the two complex symmetric systems. Each row
/// holds the linear term in the exponent and three dipole polynomials.
struct Gaussian {
    ld: Vec<C>,
    rhs: Vec<[C; 4]>,
}

impl Gaussian {
    fn new(n: usize) -> Self {
        Self {
            ld: vec![C::default(); n * n],
            rhs: vec![[C::default(); 4]; n],
        }
    }

    /// Complex symmetric LDL^T, *without* conjugation. Re(I +/- D H D)
    /// is positive definite on the time axis since H is a reflection
    /// and the thermally attenuated initial modes couple to every final
    /// direction. Its Schur complements are accretive too. Thus each
    /// pivot stays in the right half plane and the sum of their complex
    /// logs is continuous, even if the determinant winds around zero.
    /// For real exponential moments a failed pivot instead marks
    /// departure from the domain of convergence.
    fn contract(
        &mut self,
        model: &Correlation,
        channel: &Channel,
        d: &[C],
        sign: f64,
    ) -> Option<(C, [C; 3], C)> {
        let n = d.len();
        let a = &mut self.ld;
        let v = &mut self.rhs;
        let mut log_det = C::default();
        for i in 0..n {
            v[i][0] = if sign < 0. {
                d[i] * model.l[i]
            } else {
                C::default()
            };
            if !channel.slope.is_empty() {
                for k in 0..3 {
                    v[i][k + 1] = d[i] * channel.slope[i][k];
                }
            }
            let start = i * n;
            for j in 0..=i {
                a[start + j] = d[i] * d[j] * (sign * model.h[(i, j)]);
            }
            a[start + i] += 1.;
        }
        // Eliminate into the lower triangle. Only the quadratic forms
        // r^T M^-1 s are needed. Accumulate (L^-1 r)^T D^-1 (L^-1 s)
        // at each pivot, so there is no backward solve or extra matrix.
        let mut exponent = C::default();
        let mut mean = [C::default(); 3];
        let mut covariance = C::default();
        let ht = !channel.slope.is_empty();
        for k in 0..n {
            let pivot = a[k * n + k];
            if !(pivot.re > 1e-14 && pivot.re.is_finite() && pivot.im.is_finite()) {
                return None;
            }
            log_det += pivot.ln();
            let scale = 1. / pivot;
            let r = v[k];
            let u = r[0] * scale;
            exponent += r[0] * u;
            if ht {
                for j in 0..3 {
                    mean[j] += u * r[j + 1];
                    covariance += scale * r[j + 1] * r[j + 1];
                }
            }
            for i in k + 1..n {
                let t = a[i * n + k] * scale;
                for j in k + 1..=i {
                    let s = a[j * n + k];
                    a[i * n + j] -= t * s;
                }
                v[i][0] -= t * r[0];
                if ht {
                    for j in 1..4 {
                        v[i][j] -= t * r[j];
                    }
                }
            }
        }
        Some((exponent - 0.5 * log_det, mean, covariance))
    }
}

/// A scratch buffer is local to the transform or a single worker. Reuse
/// it for successive time points, including the imaginary-time tail tests.
pub(super) struct Buffer {
    d: Vec<C>,
    gaussian: Gaussian,
}

impl Correlation {
    /// F(z)=F00 exp(l^T z + z^T H z / 2) generates the two-sided
    /// normalized oscillator overlaps. A coordinate-linear dipole acts as
    /// mu + g^T(z+partial_z)/sqrt(2), giving the polynomial c + G^T z.
    /// This operation has to precede removal of unpopulated initial modes.
    pub(super) fn new(
        map: &HarmonicMap,
        kind: BandKind,
        moment: OpticalMoment<'_>,
        kelvin: f64,
    ) -> Result<Self> {
        Self::build(
            map,
            kind,
            moment.components(map.initial_cm1.len())?,
            kelvin,
            1.,
        )
    }

    /// The kinetic coupling -g·∂_q on the initial ket gives (∂_u-u)F/sqrt(2).
    /// The minus sign distinguishes hot-band interference from optical HT.
    /// The scalar signed g vector in eV occupies just one Cartesian slot.
    pub(super) fn momentum(
        map: &HarmonicMap,
        kind: BandKind,
        g: &[f64],
        kelvin: f64,
    ) -> Result<Self> {
        ensure!(
            g.len() == map.initial_cm1.len() && g.iter().all(|v| v.is_finite()),
            "one signed promoting coefficient per initial vibrational mode required"
        );
        let slopes = g.iter().map(|&x| [x, 0., 0.]).collect();
        Self::build(map, kind, vec![([0.; 3], Some(slopes))], kelvin, -1.)
    }

    /// Common overlap and population factors. The exact oscillator closure
    /// is the same for dimensionless coordinate and momentum matrix elements.
    fn build(
        map: &HarmonicMap,
        kind: BandKind,
        components: Vec<super::spectroscopy::Component>,
        kelvin: f64,
        ket_sign: f64,
    ) -> Result<Self> {
        ensure!(
            kelvin.is_finite() && kelvin >= 0.,
            "invalid vibrational temperature"
        );
        let d = map.initial_cm1.len();
        let (start, stop, wi, wf) = match kind {
            BandKind::Absorption => (0, d, &map.initial_cm1, &map.final_cm1),
            BandKind::Emission => (d, 0, &map.final_cm1, &map.initial_cm1),
        };
        let mut closure = 0.;
        let mut variance = Vec::with_capacity(d);
        let mut log_normalization = 2. * map.origin_amplitude.ln();
        let mut idx = Vec::new();
        let mut log_r = Vec::new();
        let mut energy = Vec::new();
        for (i, &w) in wi.iter().enumerate() {
            let z = if kelvin == 0. {
                f64::NEG_INFINITY
            } else {
                -w * CM1_TO_AU / (kelvin * KB_EH_K)
            };
            let norm = -z.exp_m1();
            ensure!(norm > 1e-12, "near-free oscillator in thermal density");
            log_normalization += norm.ln();
            if kelvin > 0. {
                idx.push(start + i);
                energy.push(-w);
                log_r.push(z);
            }
            variance.push(1. / norm - 0.5);
        }
        for (i, &w) in wf.iter().enumerate() {
            idx.push(stop + i);
            energy.push(w);
            log_r.push(0.);
        }
        let n = idx.len();
        let h = Array2::from_shape_fn((n, n), |(i, j)| map.quadratic[(idx[i], idx[j])]);
        let l = idx.iter().map(|&i| map.linear[i]).collect();
        let mut vertices = Vec::with_capacity(components.len());
        for (mut constant, gradients) in components {
            closure += constant.iter().map(|x| x * x).sum::<f64>();
            let mut slope = Vec::new();
            if let Some(g) = gradients {
                for i in 0..d {
                    for (k, c) in constant.iter_mut().enumerate() {
                        *c += FRAC_1_SQRT_2 * g[i][k] * map.linear[start + i];
                        closure += g[i][k].powi(2) * variance[i];
                    }
                }
                for &i in &idx {
                    let mut row = [0.; 3];
                    for j in 0..d {
                        let a = (map.quadratic[(i, start + j)]
                            + if i == start + j { ket_sign } else { 0. })
                            * FRAC_1_SQRT_2;
                        for k in 0..3 {
                            row[k] += a * g[j][k];
                        }
                    }
                    slope.push(row);
                }
            }
            vertices.push(Channel { constant, slope });
        }
        ensure!(closure.is_finite(), "nonfinite thermal strength");
        Ok(Self {
            h,
            l,
            energy,
            log_r,
            log_normalization,
            vertices,
            closure,
        })
    }

    pub(super) fn buffer(&self) -> Buffer {
        let n = self.l.len();
        Buffer {
            d: vec![C::default(); n],
            gaussian: Gaussian::new(n),
        }
    }

    /// Complex Gaussian trace of the two generating functions. For real
    /// time, D_p^2 = r_p exp(-i E_p t), r=Boltzmann or 1. In variables
    /// (z+z')/sqrt(2), (z-z')/sqrt(2) the two quadratic forms are
    /// M_minus=I-D H D and M_plus=I+D H D. Only the first has a linear
    /// exponent. The cross covariance in the dipole product is
    /// (M_minus^-1 + M_plus^-1)/2. Keep the signs of both HT vertices.
    /// A positive imaginary part of time measures the high-energy tail.
    pub(super) fn at(&self, b: &mut Buffer, time: C) -> Option<C> {
        self.scaled_at(b, time, 0.)
    }

    /// Return exp(-log_scale) C(t) without first exponentiating a very large
    /// real moment. Used for contour shifting in rare internal-conversion tails.
    pub(super) fn scaled_at(&self, b: &mut Buffer, time: C, log_scale: f64) -> Option<C> {
        if self.vertices.len() == 1 {
            let (exp, strength) = self.parts(b, time)?;
            let value = (exp - log_scale).exp() * strength;
            return (value.re.is_finite() && value.im.is_finite()).then_some(value);
        }
        self.weights(b, time)?;
        let mut answer = C::default();
        for channel in &self.vertices {
            let (exp, strength) = self.channel(b, channel)?;
            answer += (exp - log_scale).exp() * strength;
        }
        (answer.re.is_finite() && answer.im.is_finite()).then_some(answer)
    }

    /// The one-channel moment at imaginary time is positive within its
    /// convergence domain. Its logarithm sets both the tilt and alias bound.
    pub(super) fn log_moment(&self, b: &mut Buffer, tau: f64) -> Option<f64> {
        let (exp, strength) = self.parts(b, C::new(0., tau))?;
        let v = exp.re + strength.re.ln();
        v.is_finite().then_some(v)
    }

    /// Separate the Gaussian and polynomial in a single real channel.
    fn parts(&self, b: &mut Buffer, time: C) -> Option<(C, C)> {
        debug_assert_eq!(self.vertices.len(), 1);
        self.weights(b, time)?;
        self.channel(b, &self.vertices[0])
    }

    /// Half-weights on each copy of the transition generating function.
    fn weights(&self, b: &mut Buffer, time: C) -> Option<()> {
        for (p, d) in b.d.iter_mut().enumerate() {
            let exponent = 0.5 * (self.log_r[p] + self.energy[p] * time.im);
            if exponent > 350. {
                return None;
            }
            *d = C::from_polar(exponent.exp(), -0.5 * self.energy[p] * time.re);
        }
        Some(())
    }

    /// Complex Gaussian exponent and bilinear polynomial expectation.
    fn channel(&self, b: &mut Buffer, channel: &Channel) -> Option<(C, C)> {
        let (minus, mean, cm) = b.gaussian.contract(self, channel, &b.d, -1.)?;
        let (plus, _, cp) = b.gaussian.contract(self, channel, &b.d, 1.)?;
        let mut strength = 0.5 * (cm + cp);
        for (x, c) in mean.iter().zip(channel.constant) {
            let term = *x + c;
            strength += term * term;
        }
        Some((minus + plus + self.log_normalization, strength))
    }
}
