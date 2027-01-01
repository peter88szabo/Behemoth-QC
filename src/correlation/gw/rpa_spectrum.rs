//! Particle-hole RPA and RPAx excitation spectra.
//!
//! # What this computes, and how it differs from the correlation energy
//!
//! [`super::drpa`] solves the same eigenproblem but keeps only
//! `(sum_m Om_m - tr A)/2`, throwing the eigenvectors away. The roots
//! themselves are an excitation spectrum, and with the transition dipoles
//! contracted against `X+Y` they are a full absorption spectrum. Nothing new
//! has to be solved; what was discarded is retained.
//!
//! Two kernels are reachable:
//!
//! ```text
//! dRPA  A = de + (1+d)(ia|jb)                B = (1+d)(ia|jb)
//! RPAx  A = de + (1+d)(ia|jb) - (ij|ab)      B = (1+d)(ia|jb) - (ib|ja)
//! ```
//!
//! On a Hartree-Fock reference RPAx *is* time-dependent Hartree-Fock, and its
//! Tamm-Dancoff restriction is CIS. Direct RPA drops the exchange term, which
//! is why its `A - B` stays diagonal and its triplet manifold collapses to the
//! bare orbital-energy differences.
//!
//! # Why the spectrum is worth printing separately from BSE
//!
//! BSE screens the exchange term, `(ij|ab) -> W_ij,ab(0)`, on top of
//! quasiparticle energies. RPAx is the same structure with the bare
//! interaction and reference orbital energies, so the pair of them brackets
//! what screening buys: run both and the difference is attributable rather
//! than merely observed.

use anyhow::Result;
use ndarray::Array2;

use crate::correlation::bse::{
    transition_properties, TransitionProperties, SINGLET_FACTOR, TRIPLET_FACTOR,
    UNRESTRICTED_FACTOR,
};

use super::response_solver::solve_response;
use super::screening::ResponseKernel;

/// One spin manifold's spectrum.
#[derive(Clone, Debug)]
pub struct RpaManifold {
    /// `singlet`, `triplet` or `spin-conserved`.
    pub name: &'static str,
    /// `S` or `T`, the symbol the spectrum table labels roots with.
    pub symbol: char,
    /// Excitation energies in hartree, ascending.
    pub excitations: Vec<f64>,
    /// `X+Y`, one row per state. What the transition dipoles contract.
    pub amplitudes: Array2<f64>,
    /// Absent for a triplet manifold, which is dark from a singlet ground
    /// state by spin symmetry rather than by a small number.
    pub transitions: Option<TransitionProperties>,
    /// Alpha share of each state's amplitude, for an unrestricted reference.
    ///
    /// `None` for a restricted one. An unrestricted state is not a spin
    /// eigenstate, so calling it `S3` would assert a symmetry it does not
    /// have; the open-shell BSE report already prints this column instead of
    /// a state label, and this spectrum follows it.
    pub alpha_weights: Option<Vec<f64>>,
}

impl RpaManifold {
    /// Whether any root came out negative.
    ///
    /// Only reachable on the Tamm-Dancoff path: the full problem refuses an
    /// indefinite `A - B` before it gets here, but `A` alone can also be
    /// indefinite, and a negative excitation energy is the same statement
    /// about the reference said in a different place.
    pub fn negative_roots(&self) -> usize {
        self.excitations.iter().filter(|&&value| value < 0.0).count()
    }
}

/// A complete RPA or RPAx spectrum.
#[derive(Clone, Debug)]
pub struct RpaSpectrum {
    pub manifolds: Vec<RpaManifold>,
    /// Whether the exchange term was included, for labelling.
    pub exchange: bool,
    /// Whether the `B` block was dropped.
    pub tamm_dancoff: bool,
}

/// Which manifolds to solve.
#[derive(Clone, Copy, Debug)]
pub struct RpaSpectrumOptions {
    pub exchange: bool,
    pub tamm_dancoff: bool,
    pub singlet: bool,
    pub triplet: bool,
}

impl Default for RpaSpectrumOptions {
    fn default() -> Self {
        Self {
            exchange: false,
            tamm_dancoff: false,
            singlet: true,
            triplet: false,
        }
    }
}

impl RpaSpectrumOptions {
    /// The kernels to solve, in the order they should be reported.
    ///
    /// Direct RPA has no separate triplet kernel in the sense RPAx does: with
    /// no exchange term, the triplet `A` is the bare orbital-energy diagonal
    /// and `B` is zero, so its roots are orbital-energy differences and carry
    /// no information the reference table does not already show. It is still
    /// solved when asked for, because "the triplet roots are the gaps" is a
    /// statement better demonstrated than asserted.
    pub fn kernels(&self) -> Vec<ResponseKernel> {
        let mut kernels = Vec::new();
        if self.singlet {
            kernels.push(if self.exchange {
                ResponseKernel::Exchange
            } else {
                ResponseKernel::Direct
            });
        }
        if self.triplet {
            kernels.push(if self.exchange {
                ResponseKernel::ExchangeTriplet
            } else {
                ResponseKernel::DirectTriplet
            });
        }
        kernels
    }
}

/// Solves one manifold and attaches its transition properties.
///
/// `configuration_dipoles` is `(pairs, 3)` in the same particle-hole order as
/// the amplitudes; `None` skips the oscillator strengths, which is what a
/// triplet manifold wants.
///
/// # Errors
///
/// Propagates an unstable reference. Unlike the correlation energy, a spectrum
/// has nothing sensible to report when `A - B` is not positive definite: the
/// excitation energies would be imaginary, and printing their absolute values
/// as an absorption spectrum would be a lie rather than an approximation.
pub fn solve_manifold(
    a: &Array2<f64>,
    b: &Array2<f64>,
    kernel: ResponseKernel,
    unrestricted: bool,
    tamm_dancoff: bool,
    configuration_dipoles: Option<&Array2<f64>>,
    alpha_pairs: usize,
) -> Result<RpaManifold> {
    let solution = solve_response(a, b, tamm_dancoff)?;
    let triplet = matches!(
        kernel,
        ResponseKernel::ExchangeTriplet | ResponseKernel::DirectTriplet
    );

    let spin_factor = if triplet {
        TRIPLET_FACTOR
    } else if unrestricted {
        UNRESTRICTED_FACTOR
    } else {
        SINGLET_FACTOR
    };

    let transitions = match configuration_dipoles {
        // A triplet manifold is dark by symmetry; computing zeros and printing
        // them as numbers would suggest they had been found rather than known.
        Some(_) if triplet => None,
        Some(dipoles) => Some(transition_properties(
            &solution.excitations,
            &solution.x_plus_y,
            dipoles,
            spin_factor,
        )?),
        None => None,
    };

    let alpha_weights = unrestricted.then(|| {
        (0..solution.x_plus_y.nrows())
            .map(|state| {
                let row = solution.x_plus_y.row(state);
                let total: f64 = row.iter().map(|value| value * value).sum();
                if total == 0.0 {
                    return 0.0;
                }
                let alpha: f64 = row
                    .iter()
                    .take(alpha_pairs)
                    .map(|value| value * value)
                    .sum();
                alpha / total
            })
            .collect()
    });

    Ok(RpaManifold {
        name: if unrestricted {
            "spin-conserved"
        } else if triplet {
            "triplet"
        } else {
            "singlet"
        },
        symbol: if triplet { 'T' } else { 'S' },
        excitations: solution.excitations,
        amplitudes: solution.x_plus_y,
        transitions,
        alpha_weights,
    })
}
