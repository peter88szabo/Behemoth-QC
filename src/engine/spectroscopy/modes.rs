//! Force constants, mass projection and sign-continuous optical slopes.
//! Each local stencil uses a single frozen quadrature. Derivatives of the
//! transition dipole must be taken in the same electronic phase throughout.

use super::{Calculation, CalculationResult, Molecule, Task, Tracked, TrajectoryGridFreeze};
use crate::engine::{geometry::set_coords, SpectroscopicSurface};
use crate::molecule::detect_linear;
use crate::normalmode::{normal_modes, thermofuncs::freqs_au_to_cm1, NormalModeResult};
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

pub(super) struct Modes {
    pub raw: NormalModeResult,
    pub cm: Vec<f64>,
}

impl Modes {
    /// Diagonalize the mass-weighted Hessian after projecting rigid motion.
    /// A saddle point, incomplete mode set or nonstationary input cannot
    /// provide a harmonic origin. The 0.01 cm^-1 numerical null threshold is
    /// shared with the ordinary normal-mode analysis.
    pub fn from_hessian(
        m: &Molecule,
        h: &Array2<f64>,
        surface: &mut SpectroscopicSurface,
        kind: &str,
    ) -> Result<Self> {
        let coords = m.xyz.as_flattened();
        let linear = detect_linear(coords, 1e-6);
        let raw = normal_modes(&m.mass, h, linear, coords)?;
        let cm = freqs_au_to_cm1(&raw.frequencies_au);
        let imag = raw
            .negative_indices
            .iter()
            .map(|&i| cm[i])
            .collect::<Vec<_>>();
        ensure!(imag.is_empty(),"imaginary modes {imag:.3?} cm^-1, harmonic spectra need minima. Try a displaced excited_guess for a symmetry-breaking mode");
        let p = &raw.positive_indices;
        let expected = coords.len() - if linear { 5 } else { 6 };
        ensure!(
            expected > 0 && p.len() == expected,
            "{} oscillators instead of {expected}. Check stationarity and molecular linearity",
            p.len()
        );
        surface.zero_point_hartree =
            Some(0.5 * p.iter().map(|&i| raw.frequencies_au[i]).sum::<f64>());
        surface.frequencies_cm1 = p.iter().map(|&i| cm[i]).collect();
        surface.modes = p.iter().map(|&i| raw.modes.column(i).to_vec()).collect();
        surface.hessian_kind = Some(kind.to_string());
        Ok(Self { raw, cm })
    }

    /// Use the ordinary SCF Hessian path at R0. An unavailable analytical
    /// implementation can fall back to central differences. A solver failure
    /// in an available analytical driver must be reported to the caller.
    pub fn ground(
        job: &Calculation,
        m: &mut Molecule,
        well: &mut SpectroscopicSurface,
        warnings: &mut Vec<String>,
    ) -> Result<Self> {
        well.check_minimum("ground")?;
        let mut h = job.clone();
        h.task = Task::Hessian;
        let out = h.ground_force_constants(m)?;
        ensure!(
            (out.energy_hartree - well.energy_hartree).abs() < 2e-6,
            "inconsistent S0 force and Hessian references"
        );
        warnings.extend(out.warnings);
        let d = m.natoms * 3;
        let data = out
            .hessian_hartree_per_bohr2
            .context("missing ground Hessian")?;
        let a = Array2::from_shape_vec((d, d), data.into_iter().flatten().collect())?;
        Self::from_hessian(
            m,
            &a,
            well,
            &out.hessian_kind.context("missing Hessian method")?,
        )
    }

    /// Project dμ/dR into the initial *dimensionless* harmonic coordinates
    /// q_k = sqrt(ω_k) Q_k. Mass scaling is already included in L.
    pub fn slopes(&self, j: &Array2<f64>) -> Vec<[f64; 3]> {
        self.raw
            .positive_indices
            .iter()
            .map(|&k| {
                std::array::from_fn(|a| {
                    self.raw.modes.column(k).dot(&j.column(a)) / self.raw.frequencies_au[k].sqrt()
                })
            })
            .collect()
    }
}

impl SpectroscopicSurface {
    /// Capture the unperturbed energy and force in atomic units.
    pub(super) fn geometry(r: &CalculationResult, optimized: bool) -> Result<Self> {
        let g = r.flat_gradient()?;
        ensure!(
            g.len() == r.geometry.symbols.len() * 3
                && g.iter().all(|v| v.is_finite())
                && r.energy_hartree.is_finite(),
            "invalid endpoint gradient or energy"
        );
        Ok(Self {
            geometry: r.geometry.clone(),
            optimized,
            energy_hartree: r.energy_hartree,
            max_force_hartree_per_bohr: g.iter().map(|x| x.abs()).fold(0., f64::max),
            hessian_kind: None,
            zero_point_hartree: None,
            frequencies_cm1: Vec::new(),
            modes: Vec::new(),
        })
    }

    pub(super) fn check_minimum(&self, label: &str) -> Result<()> {
        ensure!(self.max_force_hartree_per_bohr<=5e-4,
            "{label} geometry is not stationary (largest force {:.4e} Eh/bohr). Optimize before computing harmonic spectra",self.max_force_hartree_per_bohr);
        Ok(())
    }
}

/// Central differences of selected-state gradients (Eh/bohr) and of
/// signed transition moments (atomic units). The gradient and dipole are
/// returned by one solve. Accumulate both Jacobians on the same stencil.
/// Do not difference oscillator strengths, which lose the sign at a dark
/// geometry. Local overlap matching is required even for fixed-index
/// tracking between minima. The electronic phase is local to each band.
pub(super) fn differences(
    job: &Calculation,
    m: &Molecule,
    center: &CalculationResult,
    step: f64,
    need_hessian: bool,
    need_slopes: bool,
) -> Result<(Option<Array2<f64>>, Option<Array2<f64>>)> {
    let n = 3 * m.natoms;
    if !need_hessian && !need_slopes {
        return Ok((None, None));
    }
    let mut local = job.clone();
    local
        .excitations
        .as_mut()
        .context("missing response")?
        .target = center.target_root;
    let tracked = Tracked::new(&local, true)?;
    let mut displaced = m.clone();
    let _scope = TrajectoryGridFreeze::if_unscoped();
    let base = tracked.evaluate(&mut displaced)?;
    ensure!(
        (base.energy_hartree - center.energy_hartree).abs() < 2e-6,
        "inconsistent origin for selected-state differences"
    );
    // Match the central moment to the phase of the endpoint reported to
    // the caller. If the dipole is identically zero the global sign at this
    // endpoint is irrelevant to its band and Raman tensor.
    let a = super::transition(center)?.transition_dipole_au;
    let b = super::transition(&base)?.transition_dipole_au;
    let sign = if a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() < 0. {
        -1.
    } else {
        1.
    };
    let mut h = need_hessian.then(|| Array2::zeros((n, n)));
    let mut j = need_slopes.then(|| Array2::zeros((n, 3)));
    let mut xyz = m.xyz.as_flattened().to_vec();
    for i in 0..n {
        let mut point = |s: f64| -> Result<CalculationResult> {
            xyz[i] = m.xyz.as_flattened()[i] + s * step;
            set_coords(&mut displaced, &xyz)?;
            xyz[i] = m.xyz.as_flattened()[i];
            tracked.evaluate(&mut displaced).with_context(|| {
                format!(
                    "state tracking at coordinate {}, displacement {:+} bohr",
                    i + 1,
                    s * step
                )
            })
        };
        let plus = point(1.)?;
        let minus = point(-1.)?;
        if let Some(h) = h.as_mut() {
            let (gp, gm) = (plus.flat_gradient()?, minus.flat_gradient()?);
            for k in 0..n {
                h[(k, i)] = (gp[k] - gm[k]) / (2. * step);
            }
        }
        if let Some(j) = j.as_mut() {
            let p = super::transition(&plus)?.transition_dipole_au;
            let q = super::transition(&minus)?.transition_dipole_au;
            for k in 0..3 {
                j[(i, k)] = sign * (p[k] - q[k]) / (2. * step);
            }
        }
    }
    if let Some(h) = h.as_mut() {
        let mut worst = 0.0_f64;
        for i in 0..n {
            for k in 0..i {
                let (a, b) = (h[(i, k)], h[(k, i)]);
                worst = worst.max((a - b).abs());
                h[(i, k)] = (a + b) * 0.5;
                h[(k, i)] = h[(i, k)];
            }
        }
        ensure!(worst<5e-4,"asymmetric state Hessian ({worst:.3e} Eh/bohr²), check SCF and state convergence or reduce step_bohr");
    }
    Ok((h, j))
}

/// Derivatives at one tracked endpoint. Only spin-allowed optical
/// calculations request a transition moment Jacobian or Raman tensors.
pub(super) struct OpticalPoint {
    pub hessian: Array2<f64>,
    pub slopes: Option<Array2<f64>>,
    pub polarizability: Option<Vec<[[f64; 3]; 3]>>,
}

#[cfg(feature = "libxc")]
/// Use the actual root reached by tracking at this geometry. The state
/// Hessian in Eh/bohr² is sufficient for ZPE and pure FC overlaps, even
/// when the electric transition is spin forbidden. Request the separate
/// singlet optical response only for dipole slopes or static Raman.
pub(super) fn analytical(
    job: &Calculation,
    m: &mut Molecule,
    center: &CalculationResult,
    slopes: bool,
    raman: bool,
) -> Result<OpticalPoint> {
    use crate::hamiltonian::tddft::{
        restricted_kohn_sham_excited_state_hessian, restricted_kohn_sham_optical_hessian,
    };
    let k = center.target_root.context("missing endpoint root")? - 1;
    let mut opt = job.response_options()?;
    opt.davidson_tolerance = opt.davidson_tolerance.min(1e-10);
    opt.gradient_response_tolerance = opt.gradient_response_tolerance.min(opt.davidson_tolerance);
    opt.zvector_tolerance = opt.zvector_tolerance.min(opt.davidson_tolerance);
    let scf = job.ks_options(m)?;
    let mut h = if slopes || raman {
        restricted_kohn_sham_optical_hessian(m, &scf, &opt, job.ks_spec(), k, raman)?
    } else {
        restricted_kohn_sham_excited_state_hessian(m, &scf, &opt, job.ks_spec(), k, false)?
    };
    let g = h.gradient;
    ensure!(
        g.root == k
            && (center.energy_hartree - g.ground_state_energy - g.excitation_energy).abs() < 2e-6,
        "endpoint and analytical Hessian refer to different states"
    );
    job.complete_state_curvature(m, &mut h.hessian)?;
    if !slopes && !raman {
        return Ok(OpticalPoint {
            hessian: h.hessian,
            slopes: None,
            polarizability: None,
        });
    }
    let optics = h.optics.context("missing optical response")?;
    let moment = super::transition(center)?.transition_dipole_au;
    let sign = if moment
        .iter()
        .zip(optics.transition_dipole)
        .map(|(x, y)| x * y)
        .sum::<f64>()
        < 0.
    {
        -1.
    } else {
        1.
    };
    ensure!(
        moment
            .iter()
            .zip(optics.transition_dipole)
            .all(|(x, y)| (x - sign * y).abs() < 1e-6 * (1. + x.abs())),
        "inconsistent transition moment at the endpoint"
    );
    // Root amplitudes have arbitrary sign. Use the same gauge for the
    // moment and its slopes to preserve Condon/Herzberg–Teller interference.
    let slopes = slopes.then(|| optics.transition_derivatives * sign);
    Ok(OpticalPoint {
        hessian: h.hessian,
        slopes,
        polarizability: optics.static_derivatives,
    })
}

#[cfg(not(feature = "libxc"))]
pub(super) fn analytical(
    _: &Calculation,
    _: &mut Molecule,
    _: &CalculationResult,
    _: bool,
    _: bool,
) -> Result<OpticalPoint> {
    anyhow::bail!("TDDFT optical response requires the libxc feature")
}
