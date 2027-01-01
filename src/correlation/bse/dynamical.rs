//! The frequency-dependent Bethe-Salpeter kernel.
//!
//! P.-F. Loos and X. Blase, J. Chem. Phys. 153, 114120 (2020),
//! <https://doi.org/10.1063/5.0023168>. The static eigenvector supplies the
//! unperturbed state in the first-order dynamical correction below.
//!
//! # What the static kernel threw away
//!
//! The Bethe-Salpeter kernel is `-W(omega)`, and the static approximation
//! evaluates it once at `omega = 0`. That is what turns the problem into an
//! ordinary eigenproblem, and it is also the approximation that makes BSE@GW
//! systematically misplace states with double-excitation character: the
//! frequency dependence of `W` is precisely what encodes coupling to those
//! configurations.
//!
//! Restoring it makes the eigenvalue problem non-linear -- the matrix depends
//! on the eigenvalue being sought -- so it is not solved directly. The
//! standard treatment, and the one QuAcK's `RGW_phBSE_dynamic_perturbation`
//! implements, is **first-order perturbation theory on top of the static
//! solution**:
//!
//! ```text
//! Om_dyn = Z * <X| K(Om_stat) - K_stat |X>          Om = Om_stat + Om_dyn
//! Z      = 1 / (1 - <X| dK/dOm |X>)
//! ```
//!
//! `Z` is a renormalisation exactly analogous to the quasiparticle weight in
//! GW, and for the same reason: both come from linearising a self-consistent
//! equation about its static solution. A `Z` far from one means the
//! perturbative treatment is being asked to do too much and the correction
//! should not be trusted.
//!
//! # The kernel
//!
//! ```text
//! K_dyn(ia,jb; Om) = -2 sum_m rho(i,j,m) rho(a,b,m) [ f(e1) + f(e2) ]
//!   e1 = Om - Om_m - (e_a - e_j)      e2 = Om - Om_m - (e_b - e_i)
//!   f(e) = e / (e^2 + eta^2)
//! ```
//!
//! and its frequency derivative, which supplies `Z`:
//!
//! ```text
//! dK/dOm (ia,jb; Om) = 2 sum_m rho(i,j,m) rho(a,b,m) [ g(e1) + g(e2) ]
//!   g(e) = (e^2 - eta^2) / (e^2 + eta^2)^2
//! ```
//!
//! The two signs conspire: `d/de [ e/(e^2+eta^2) ] = (eta^2 - e^2)/(...)^2`,
//! and the kernel itself carries a leading minus, so the derivative comes out
//! positive. Getting either sign alone wrong leaves the *structure* intact and
//! only scales the correction, which is why it cost a debugging round here.
//!
//! Two things are worth stating because neither is guessable:
//!
//! * **The prefactor is two, not the four of the static kernel.** The static
//!   kernel's four is a spin factor times a two-pole factor; here the two
//!   poles are written out explicitly as `e1` and `e2`, so only the spin
//!   factor remains.
//! * **The denominators mix occupied and virtual energies across the pair**
//!   -- `e_a - e_j` couples the bra's virtual to the ket's occupied. Using
//!   `e_a - e_i` instead gives a plausible, wrong, and diagonal-looking
//!   kernel.
//!
//! # Quasiparticle energies, not mean-field ones
//!
//! `e_a` and `e_j` above are the **GW quasiparticle** energies, the same ones
//! on the static `A` diagonal. That is what makes the poles of this kernel
//! line up with the excitations the static problem produced.

use anyhow::{ensure, Result};
use ndarray::{Array2, Array3};

use crate::correlation::gw::OrbitalWindow;

/// The dynamical kernel and its frequency derivative at one frequency.
pub struct DynamicalKernel {
    /// `K(Om)`, indexed in the composite particle-hole order.
    pub kernel: Array2<f64>,
    /// `dK/dOm` at the same frequency.
    pub derivative: Array2<f64>,
}

/// Builds `K(Om)` and `dK/dOm` for one excitation energy.
///
/// `quasiparticle` are the GW energies over the screening window's active
/// orbitals; `density` and `excitations` are the screening's `rho` and `Om_m`.
pub fn dynamical_kernel<S: ndarray::Data<Elem = f64>>(
    density: &ndarray::ArrayBase<S, ndarray::Ix3>,
    excitations: &[f64],
    quasiparticle: &[f64],
    window: &OrbitalWindow,
    frequency: f64,
    broadening: f64,
) -> Result<DynamicalKernel> {
    let occupied = window.active_occupied_count();
    let virtuals = window.active_virtual_count();
    let orbitals = window.active_orbital_count();
    let pairs = window.particle_hole_dimension();
    let states = excitations.len();

    ensure!(
        density.dim() == (orbitals, orbitals, states),
        "the excitation densities are {:?} but this window has {orbitals} active orbitals and \
         {states} excitations",
        density.dim()
    );
    ensure!(
        quasiparticle.len() == orbitals,
        "the quasiparticle energies cover {} orbitals but this window has {orbitals}",
        quasiparticle.len()
    );
    ensure!(
        broadening >= 0.0,
        "the kernel broadening must not be negative, got {broadening}"
    );

    let eta_squared = broadening * broadening;
    // `f` is the real part of `1/(e - i eta)`; `g` is its derivative. Written
    // out rather than left as `1/e` so a non-zero broadening stays consistent
    // between the kernel and the `Z` it produces.
    let value = |gap: f64| -> f64 {
        let denominator = gap * gap + eta_squared;
        if denominator == 0.0 {
            0.0
        } else {
            gap / denominator
        }
    };
    let slope = |gap: f64| -> f64 {
        let denominator = gap * gap + eta_squared;
        if denominator == 0.0 {
            0.0
        } else {
            (gap * gap - eta_squared) / (denominator * denominator)
        }
    };

    let mut kernel = Array2::<f64>::zeros((pairs, pairs));
    let mut derivative = Array2::<f64>::zeros((pairs, pairs));

    for i in 0..occupied {
        for a in 0..virtuals {
            let ia = i * virtuals + a;
            for j in 0..occupied {
                for b in 0..virtuals {
                    let jb = j * virtuals + b;
                    let mut sum = 0.0;
                    let mut sum_slope = 0.0;
                    for (m, &omega) in excitations.iter().enumerate() {
                        let amplitude = density[(i, j, m)]
                            * density[(occupied + a, occupied + b, m)];
                        // The two poles couple across the pair: the bra's
                        // virtual against the ket's occupied, and vice versa.
                        let first = frequency
                            - omega
                            - (quasiparticle[occupied + a] - quasiparticle[j]);
                        let second = frequency
                            - omega
                            - (quasiparticle[occupied + b] - quasiparticle[i]);
                        sum += amplitude * (value(first) + value(second));
                        sum_slope += amplitude * (slope(first) + slope(second));
                    }
                    kernel[(ia, jb)] = -2.0 * sum;
                    derivative[(ia, jb)] = 2.0 * sum_slope;
                }
            }
        }
    }
    Ok(DynamicalKernel {
        kernel,
        derivative,
    })
}

/// The open-shell dynamical kernel, block diagonal in spin.
///
/// As with the static kernel the prefactor halves -- the spin sum is explicit
/// in the two blocks of the particle-hole index -- and the alpha-beta corners
/// vanish because `W` connects an occupied pair to a virtual pair of the same
/// spin.
pub fn unrestricted_dynamical_kernel(
    densities: &[Array3<f64>; 2],
    excitations: &[f64],
    quasiparticle: [&[f64]; 2],
    windows: [&OrbitalWindow; 2],
    frequency: f64,
    broadening: f64,
) -> Result<DynamicalKernel> {
    ensure!(
        broadening >= 0.0,
        "the kernel broadening must not be negative, got {broadening}"
    );
    let alpha_pairs = windows[0].particle_hole_dimension();
    let total_pairs = alpha_pairs + windows[1].particle_hole_dimension();
    let states = excitations.len();

    let eta_squared = broadening * broadening;
    let value = |gap: f64| -> f64 {
        let denominator = gap * gap + eta_squared;
        if denominator == 0.0 { 0.0 } else { gap / denominator }
    };
    let slope = |gap: f64| -> f64 {
        let denominator = gap * gap + eta_squared;
        if denominator == 0.0 {
            0.0
        } else {
            (gap * gap - eta_squared) / (denominator * denominator)
        }
    };

    let mut kernel = Array2::<f64>::zeros((total_pairs, total_pairs));
    let mut derivative = Array2::<f64>::zeros((total_pairs, total_pairs));

    for spin in 0..2 {
        let window = windows[spin];
        let occupied = window.active_occupied_count();
        let virtuals = window.active_virtual_count();
        let orbitals = window.active_orbital_count();
        let density = &densities[spin];
        let energies = quasiparticle[spin];
        ensure!(
            density.dim() == (orbitals, orbitals, states),
            "the spin-{spin} excitation densities are {:?} but its window has {orbitals} \
             active orbitals and there are {states} excitations",
            density.dim()
        );
        ensure!(
            energies.len() == orbitals,
            "the spin-{spin} quasiparticle energies cover {} orbitals but its window has \
             {orbitals}",
            energies.len()
        );

        let offset = spin * alpha_pairs;
        for i in 0..occupied {
            for a in 0..virtuals {
                let ia = offset + i * virtuals + a;
                for j in 0..occupied {
                    for b in 0..virtuals {
                        let jb = offset + j * virtuals + b;
                        let mut sum = 0.0;
                        let mut sum_slope = 0.0;
                        for (m, &omega) in excitations.iter().enumerate() {
                            let amplitude =
                                density[(i, j, m)] * density[(occupied + a, occupied + b, m)];
                            let first =
                                frequency - omega - (energies[occupied + a] - energies[j]);
                            let second =
                                frequency - omega - (energies[occupied + b] - energies[i]);
                            sum += amplitude * (value(first) + value(second));
                            sum_slope += amplitude * (slope(first) + slope(second));
                        }
                        kernel[(ia, jb)] = -sum;
                        derivative[(ia, jb)] = sum_slope;
                    }
                }
            }
        }
    }
    Ok(DynamicalKernel {
        kernel,
        derivative,
    })
}

/// One root's first-order dynamical correction.
#[derive(Clone, Copy, Debug)]
pub struct DynamicalCorrection {
    /// The static Tamm-Dancoff excitation energy, in hartree.
    pub static_energy: f64,
    /// `Om_stat + Om_dyn`.
    pub corrected_energy: f64,
    /// The shift itself, `Om_dyn`.
    pub shift: f64,
    /// `Z = 1/(1 - <X|dK/dOm|X>)`, the analogue of a quasiparticle weight.
    pub renormalisation: f64,
}

/// Contracts a dynamical kernel against one root's amplitudes.
///
/// Shared by the closed- and open-shell paths: once the kernel exists the
/// perturbation formula does not care which built it.
fn correction_from_kernel(
    dynamical: &DynamicalKernel,
    static_kernel: &Array2<f64>,
    amplitude: ndarray::ArrayView1<'_, f64>,
    energy: f64,
) -> DynamicalCorrection {
    let pairs = amplitude.len();
    let mut shift = 0.0;
    let mut slope = 0.0;
    for ia in 0..pairs {
        let left = amplitude[ia];
        if left == 0.0 {
            continue;
        }
        for jb in 0..pairs {
            let weight = left * amplitude[jb];
            shift += weight * (dynamical.kernel[(ia, jb)] - static_kernel[(ia, jb)]);
            slope += weight * dynamical.derivative[(ia, jb)];
        }
    }
    let renormalisation = 1.0 / (1.0 - slope);
    let shift = renormalisation * shift;
    DynamicalCorrection {
        static_energy: energy,
        corrected_energy: energy + shift,
        shift,
        renormalisation,
    }
}

/// The open-shell counterpart of [`dynamical_corrections`].
#[allow(clippy::too_many_arguments)]
pub fn unrestricted_dynamical_corrections(
    amplitudes: &Array2<f64>,
    static_energies: &[f64],
    static_kernel: &Array2<f64>,
    densities: &[Array3<f64>; 2],
    excitations: &[f64],
    quasiparticle: [&[f64]; 2],
    windows: [&OrbitalWindow; 2],
    broadening: f64,
    roots: usize,
) -> Result<Vec<DynamicalCorrection>> {
    let pairs =
        windows[0].particle_hole_dimension() + windows[1].particle_hole_dimension();
    ensure!(
        amplitudes.ncols() == pairs,
        "the amplitudes span {} pairs but the two windows have {pairs}",
        amplitudes.ncols()
    );
    ensure!(
        static_kernel.dim() == (pairs, pairs),
        "the static kernel is {:?} but the combined space is {pairs}",
        static_kernel.dim()
    );

    let wanted = roots.min(static_energies.len()).min(amplitudes.nrows());
    let mut corrections = Vec::with_capacity(wanted);
    for root in 0..wanted {
        let energy = static_energies[root];
        let dynamical = unrestricted_dynamical_kernel(
            densities,
            excitations,
            quasiparticle,
            windows,
            energy,
            broadening,
        )?;
        corrections.push(correction_from_kernel(
            &dynamical,
            static_kernel,
            amplitudes.row(root),
            energy,
        ));
    }
    Ok(corrections)
}

/// Applies the first-order dynamical correction to the static roots.
///
/// # Why this is perturbative rather than self-consistent
///
/// Iterating `Om` to self-consistency inside the kernel would need one
/// `nS x nS` build per iteration per root, and the correction is small by
/// construction: if it were not, first-order perturbation theory would be the
/// wrong tool and the `Z` printed alongside would say so.
pub fn dynamical_corrections<S: ndarray::Data<Elem = f64>>(
    amplitudes: &Array2<f64>,
    static_energies: &[f64],
    static_kernel: &Array2<f64>,
    density: &ndarray::ArrayBase<S, ndarray::Ix3>,
    excitations: &[f64],
    quasiparticle: &[f64],
    window: &OrbitalWindow,
    broadening: f64,
    roots: usize,
) -> Result<Vec<DynamicalCorrection>> {
    let pairs = window.particle_hole_dimension();
    ensure!(
        amplitudes.ncols() == pairs,
        "the amplitudes span {} pairs but this window has {pairs}",
        amplitudes.ncols()
    );
    ensure!(
        static_kernel.dim() == (pairs, pairs),
        "the static kernel is {:?} but this window has {pairs} particle-hole pairs",
        static_kernel.dim()
    );

    let wanted = roots.min(static_energies.len()).min(amplitudes.nrows());
    let mut corrections = Vec::with_capacity(wanted);

    for root in 0..wanted {
        let energy = static_energies[root];
        let dynamical = dynamical_kernel(
            density,
            excitations,
            quasiparticle,
            window,
            energy,
            broadening,
        )?;
        corrections.push(correction_from_kernel(
            &dynamical,
            static_kernel,
            amplitudes.row(root),
            energy,
        ));
    }
    Ok(corrections)
}
