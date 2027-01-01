//! The screened Coulomb interaction, as a direct-RPA spectrum.
//!
//! `W` is what makes GW more than Hartree-Fock. Stage 1 obtains it the way
//! QuAcK does: by diagonalising the direct-RPA particle-hole problem and
//! keeping its excitations `Om(m)` and transition vectors `(X+Y)_{ia,m}`, from
//! which the self-energy is a sum over poles.
//!
//! # Direct RPA, not TDHF
//!
//! GW's `W` is the *direct* ring series. The exchange term that a
//! time-dependent Hartree-Fock response would carry is absent by construction,
//! so for a restricted reference
//!
//! ```text
//! A_{ia,jb} = (eps_a - eps_i) delta_ij delta_ab + 2 (ia|jb)
//! B_{ia,jb} =                                     2 (ia|jb)
//! ```
//!
//! and the two differ only in the diagonal. That is not a coincidence to be
//! rediscovered later: it means `A - B` is *exactly diagonal*, which removes
//! the one numerically delicate step of the Casida-style solve.
//!
//! # Why `A - B` being diagonal matters
//!
//! The standard route factorises `(A-B)^{1/2} (A+B) (A-B)^{1/2}` and needs
//! `A-B` positive definite. QuAcK diagonalises `A-B` densely and warns when an
//! eigenvalue comes out negative. Here the matrix is known diagonal with
//! entries `eps_a - eps_i`, so the square root is elementwise, costs nothing,
//! and the positivity condition reduces to something with a physical reading:
//! an occupied orbital above a virtual one, which is an unconverged or
//! unstable reference rather than a linear-algebra accident.
//!
//! # TDA_W
//!
//! Setting [`ScreeningOptions::tamm_dancoff`] drops `B` and diagonalises `A`
//! alone, which is QuAcK's `TDA_W`. It halves the work and changes the answer;
//! it is not an approximation to be switched on silently.

use anyhow::{bail, ensure, Result};
use ndarray::parallel::prelude::*;
use ndarray::{Array2, Axis};

use super::integrals::GwIntegrals;
use super::orbital_window::OrbitalWindow;
use super::response_solver::solve_response;
use crate::numeric::linalg::{Backend, LinAlg};

/// Which particle-hole kernel the response problem is built with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResponseKernel {
    /// Direct ring series only: `A = de + 2(ia|jb)`, `B = 2(ia|jb)`.
    ///
    /// This is what `W` in a GW calculation means, and it is the default
    /// everywhere for that reason: adding exchange here would silently change
    /// the screening every quasiparticle energy is built from.
    #[default]
    Direct,
    /// Rings plus exchange: `A` gains `-(ij|ab)` and `B` gains `-(ib|ja)`.
    ///
    /// The resulting eigenvalues are the TDHF excitation energies, and the
    /// plasmon trace over them is the RPAx correlation energy.
    Exchange,
    /// The triplet channel of the exchange kernel: `A = de - (ij|ab)`,
    /// `B = -(ib|ja)`.
    ///
    /// A closed-shell RPAx has two spin-adapted manifolds, and the ground-state
    /// correlation energy is the sum over both. Direct RPA has no such split --
    /// its kernel is spin independent and the factor of two absorbs the sum --
    /// so this variant exists only for RPAx.
    ExchangeTriplet,
    /// The triplet channel of the *direct* kernel: `A = de`, `B = 0`.
    ///
    /// With no exchange term there is nothing left once `(1+d) = 0` removes
    /// the Coulomb one, so the roots are the bare orbital-energy differences
    /// and the plasmon trace over them is exactly zero -- which is why direct
    /// RPA reports a vanishing triplet correlation energy. It exists so a
    /// direct-RPA *spectrum* can show its triplet manifold rather than
    /// borrowing RPAx's, which would silently put an exchange term into a
    /// method defined by not having one.
    DirectTriplet,
}

/// How `W` is obtained.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScreeningOptions {
    /// QuAcK's `TDA_W`: drop the `B` block from the screening.
    pub tamm_dancoff: bool,
    /// Direct rings, or rings plus exchange.
    pub kernel: ResponseKernel,
}

/// The direct-RPA spectrum that defines `W`.
#[derive(Clone, Debug)]
pub struct Screening {
    /// `Om(m)`, ascending, one per particle-hole pair.
    pub excitations: Vec<f64>,
    /// `(X+Y)`, row `m` is state `m`, column is the composite `ia` index.
    ///
    /// Row-major in the state matches QuAcK's `XpY(nS,nS)` after its
    /// transpose, and is the layout the excitation-density contraction wants.
    pub x_plus_y: Array2<f64>,
    /// The RPA correlation energy, `0.5 (sum_m Om_m - tr A)`.
    pub correlation_energy: f64,
}

/// The composite particle-hole index, `ia = i * n_virtual + a`.
///
/// Matches QuAcK's `ia = a - nO + (i - nC - 1) * nn` once both are made
/// zero-based, so transition vectors are interchangeable between the two
/// codes without a permutation.
pub fn pair_index(window: &OrbitalWindow, occupied: usize, virtual_: usize) -> usize {
    occupied * window.active_virtual_count() + virtual_
}

/// Builds the direct-RPA `A` and `B` blocks for one spin channel.
///
/// Returned together because they share the integral block, which is the
/// expensive part.
pub fn direct_rpa_matrices(
    integrals: &dyn GwIntegrals,
    orbital_energies: &[f64],
    window: &OrbitalWindow,
    spin: usize,
) -> Result<(Array2<f64>, Array2<f64>)> {
    response_matrices(
        integrals,
        orbital_energies,
        window,
        spin,
        ResponseKernel::Direct,
    )
}

/// Builds `A` and `B` for either kernel.
pub fn response_matrices(
    integrals: &dyn GwIntegrals,
    orbital_energies: &[f64],
    window: &OrbitalWindow,
    spin: usize,
    kernel: ResponseKernel,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let gaps = particle_hole_energies(orbital_energies, window)?;
    let dimension = gaps.len();
    let occupied = window.active_occupied_count();
    let virtuals = window.active_virtual_count();

    let coulomb = integrals.occupied_virtual_pairs(spin, spin)?;
    ensure!(
        coulomb.dim() == (occupied, virtuals, occupied, virtuals),
        "the (ia|jb) block came back as {:?}, expected {:?}",
        coulomb.dim(),
        (occupied, virtuals, occupied, virtuals)
    );

    // The exchange block is fetched only when it is wanted: it is a second
    // four-index transform, and a GW screening must never pay for it.
    let exchange = match kernel {
        ResponseKernel::Direct | ResponseKernel::DirectTriplet => None,
        ResponseKernel::Exchange | ResponseKernel::ExchangeTriplet => {
            Some(integrals.occupied_occupied_virtual_virtual(spin, spin)?)
        }
    };
    let coulomb_factor = match kernel {
        ResponseKernel::Direct | ResponseKernel::Exchange => 2.0,
        ResponseKernel::ExchangeTriplet | ResponseKernel::DirectTriplet => 0.0,
    };

    // A and B share the direct interaction. Exchange requires two
    // different index permutations, included only for phRPAx.
    let mut a = Array2::<f64>::zeros((dimension, dimension));
    let mut b = Array2::<f64>::zeros((dimension, dimension));
    // `pair_index` is `i * virtuals + va`, so row `ia` depends on one `(i, va)`
    // only: splitting on rows hands each thread a disjoint slice of both
    // matrices and needs no synchronisation. This fill is `nS^2` element
    // writes with a four-index lookup each, and it was the largest serial
    // region left in the screening.
    let exchange = exchange.as_ref();
    a.axis_iter_mut(Axis(0))
        .into_par_iter()
        .zip(b.axis_iter_mut(Axis(0)).into_par_iter())
        .enumerate()
        .for_each(|(ia, (mut a_row, mut b_row))| {
            let i = ia / virtuals;
            let va = ia % virtuals;
            for j in 0..occupied {
                for vb in 0..virtuals {
                    let jb = pair_index(window, j, vb);
                    // The Coulomb term carries two in the singlet channel and
                    // vanishes in the triplet one, exactly as in BSE.
                    let coupling = coulomb_factor * coulomb[(i, va, j, vb)];
                    a_row[jb] = coupling;
                    b_row[jb] = coupling;
                    if let Some(exchange) = exchange {
                        // (ij|ab) in A and (ib|ja) in B.
                        a_row[jb] -= exchange[(i, j, va, vb)];
                        b_row[jb] -= coulomb[(i, vb, j, va)];
                    }
                }
            }
        });
    for (ia, gap) in gaps.iter().enumerate() {
        a[(ia, ia)] += gap;
    }
    Ok((a, b))
}

/// Solves the direct-RPA problem and returns the screening it defines.
pub fn direct_rpa_screening(
    integrals: &dyn GwIntegrals,
    orbital_energies: &[f64],
    window: &OrbitalWindow,
    spin: usize,
    options: &ScreeningOptions,
) -> Result<Screening> {
    let gaps = particle_hole_energies(orbital_energies, window)?;
    let (a, b) =
        response_matrices(integrals, orbital_energies, window, spin, options.kernel)?;
    match options.kernel {
        // `A - B` is diagonal here, which is the whole reason the direct path
        // is cheaper.
        ResponseKernel::Direct | ResponseKernel::DirectTriplet => {
            solve_direct_rpa(&a, &b, &gaps, options.tamm_dancoff)
        }
        ResponseKernel::Exchange | ResponseKernel::ExchangeTriplet => {
            let trace: f64 = (0..gaps.len()).map(|ia| a[(ia, ia)]).sum();
            let solution = solve_response(&a, &b, options.tamm_dancoff)?;
            let correlation_energy =
                0.5 * (solution.excitations.iter().sum::<f64>() - trace);
            Ok(Screening {
                excitations: solution.excitations,
                x_plus_y: solution.x_plus_y,
                correlation_energy,
            })
        }
    }
}

/// Solves a direct-RPA problem given its blocks and its particle-hole gaps.
///
/// Shared by the restricted and unrestricted builders. The two differ only in
/// how `A` and `B` are filled -- one spin channel with a factor of two, or two
/// channels with an explicit spin sum -- and not at all in how the resulting
/// eigenproblem is solved. Keeping the solve in one place is what makes the
/// unrestricted path a builder rather than a second copy of the numerics.
///
/// `gaps` must be `A - B` on the diagonal, which for direct RPA it is.
/// The direct-RPA correlation energy alone, without eigenvectors.
///
/// # Why this exists beside [`solve_direct_rpa`]
///
/// The plasmon formula is `0.5 (sum_m Om_m - tr A)`: eigen*values* only. The
/// screening needs the eigenvectors too, because `rho(p,q,m)` contracts
/// `X+Y` -- but a bare `method = HF dRPA-plasmon` never looks at them, and neither
/// does the trace the RPAx manifolds sum. Asking LAPACK for eigenvectors it
/// will not be asked for costs roughly a factor of three on the `nS x nS`
/// problem, which is the dominant cost of those routes.
pub(super) fn direct_rpa_correlation_energy_only(
    a: &Array2<f64>,
    b: &Array2<f64>,
    gaps: &[f64],
    tamm_dancoff: bool,
) -> Result<f64> {
    let dimension = gaps.len();
    ensure!(
        a.dim() == (dimension, dimension) && b.dim() == (dimension, dimension),
        "the direct-RPA blocks are {:?} and {:?} but there are {dimension} particle-hole pairs",
        a.dim(),
        b.dim()
    );
    let trace: f64 = (0..dimension).map(|ia| a[(ia, ia)]).sum();
    let linalg = LinAlg::new(Backend::Auto)?;

    let excitations = if tamm_dancoff {
        linalg.symmetric_eigenvalues(a)?
    } else {
        // `A - B` is exactly diagonal here, so its square root is elementwise
        // and no first eigendecomposition is needed at all.
        let root: Vec<f64> = gaps.iter().map(|gap| gap.sqrt()).collect();
        let mut hermitian = Array2::<f64>::zeros((dimension, dimension));
        for row in 0..dimension {
            for column in 0..dimension {
                hermitian[(row, column)] =
                    root[row] * (a[(row, column)] + b[(row, column)]) * root[column];
            }
        }
        let squared = linalg.symmetric_eigenvalues(&hermitian)?;
        squared.mapv(|value| value.max(0.0).sqrt())
    };
    Ok(0.5 * (excitations.sum() - trace))
}

pub(super) fn solve_direct_rpa(
    a: &Array2<f64>,
    b: &Array2<f64>,
    gaps: &[f64],
    tamm_dancoff: bool,
) -> Result<Screening> {
    let dimension = gaps.len();
    ensure!(
        a.dim() == (dimension, dimension) && b.dim() == (dimension, dimension),
        "the direct-RPA blocks are {:?} and {:?} but there are {dimension} particle-hole pairs",
        a.dim(),
        b.dim()
    );
    // Taken before anything scales or overwrites `A`: the plasmon formula
    // needs the trace of the block that was actually diagonalised.
    let trace: f64 = (0..dimension).map(|ia| a[(ia, ia)]).sum();
    let linalg = LinAlg::new(Backend::Auto)?;

    let (excitations, x_plus_y) = if tamm_dancoff {
        let (values, vectors) = linalg.eigh_divide_conquer(a)?;
        // `eigh` returns eigenvectors as columns; the excitation-density
        // contraction wants states as rows, so transpose once here rather
        // than indexing backwards everywhere downstream.
        let mut x_plus_y = Array2::<f64>::zeros((dimension, dimension));
        for m in 0..dimension {
            for ia in 0..dimension {
                x_plus_y[(m, ia)] = vectors[(ia, m)];
            }
        }
        (values.to_vec(), x_plus_y)
    } else {
        // `A - B` is exactly `diag(eps_a - eps_i)` for direct RPA, so its
        // square root is elementwise. QuAcK diagonalises the matrix to get
        // here; the shortcut is both cheaper and exact, and it turns the
        // positive-definiteness requirement into the gap check already done
        // by the caller.
        let root: Vec<f64> = gaps.iter().map(|gap| gap.sqrt()).collect();
        let mut hermitian = Array2::<f64>::zeros((dimension, dimension));
        for row in 0..dimension {
            for column in 0..dimension {
                hermitian[(row, column)] =
                    root[row] * (a[(row, column)] + b[(row, column)]) * root[column];
            }
        }
        let (squared, vectors) = linalg.eigh_divide_conquer(&hermitian)?;

        let mut excitations = Vec::with_capacity(dimension);
        for (m, value) in squared.iter().enumerate() {
            if *value <= 0.0 {
                bail!(
                    "direct-RPA root {m} came out at {value:.6e}, which is not a positive \
                     squared excitation energy; the reference has a particle-hole instability \
                     and cannot define a screened interaction"
                );
            }
            excitations.push(value.sqrt());
        }

        // XpY = Z^T (A-B)^{1/2}, each row then divided by sqrt(Om).
        let mut x_plus_y = Array2::<f64>::zeros((dimension, dimension));
        for m in 0..dimension {
            let scale = 1.0 / excitations[m].sqrt();
            for jb in 0..dimension {
                x_plus_y[(m, jb)] = vectors[(jb, m)] * root[jb] * scale;
            }
        }
        (excitations, x_plus_y)
    };

    let correlation_energy = 0.5 * (excitations.iter().sum::<f64>() - trace);
    Ok(Screening {
        excitations,
        x_plus_y,
        correlation_energy,
    })
}

/// `eps_a - eps_i` for every active particle-hole pair, in composite order.
///
/// This *is* `A - B` for direct RPA, and the self-energy denominators reuse
/// the same orbital energies, so it is written once here.
pub fn particle_hole_energies(
    orbital_energies: &[f64],
    window: &OrbitalWindow,
) -> Result<Vec<f64>> {
    ensure!(
        orbital_energies.len() == window.total_orbitals(),
        "the screening was given {} orbital energies for {} orbitals",
        orbital_energies.len(),
        window.total_orbitals()
    );
    let mut energies = Vec::with_capacity(window.particle_hole_dimension());
    for i in window.active_occupied() {
        for a in window.active_virtual() {
            let gap = orbital_energies[a] - orbital_energies[i];
            if gap <= 0.0 {
                bail!(
                    "orbital {a} lies at or below occupied orbital {i} ({:.6} vs {:.6} Eh), so \
                     the particle-hole gap is not positive and the reference is unstable or \
                     unconverged; direct RPA cannot screen from it",
                    orbital_energies[a],
                    orbital_energies[i]
                );
            }
            energies.push(gap);
        }
    }
    Ok(energies)
}
