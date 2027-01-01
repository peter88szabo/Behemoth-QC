//! The `Sig_x - v_xc` correction for a Kohn-Sham starting point.
//!
//! A Hartree-Fock determinant's orbital energies already contain the exact
//! exchange self-energy, so GW simply adds correlation on top. A Kohn-Sham
//! determinant's do not: they contain a local (or partly local) exchange-
//! correlation potential instead, and that has to be taken out and replaced.
//!
//! ```text
//! e^QP_p = eps_p + [Sig_x(p) - v_xc(p)] + Sig_c(p, e^QP_p)
//! ```
//!
//! # Hybrids need the exchange fraction
//!
//! Behemoth's restricted Kohn-Sham matrix is
//!
//! ```text
//! F = h + J + a_x (-K/2) + V_xc^DFA
//! ```
//!
//! so the operator already sitting in the orbital energies is
//! `a_x Sig_x + V_xc^DFA`, not `V_xc^DFA` alone. The correction is therefore
//!
//! ```text
//! Sig_x - (a_x Sig_x + v_xc^DFA) = (1 - a_x) Sig_x - v_xc^DFA
//! ```
//!
//! which correctly collapses to zero for `a_x = 1` with no local part -- the
//! Hartree-Fock case. Using `Sig_x - v_xc^DFA` for a hybrid instead, the
//! obvious transcription of the textbook formula, double-counts the exact
//! exchange already in the reference and is wrong by `a_x Sig_x`: several
//! electronvolts for PBE0.
//!
//! # No QuAcK reference exists for this
//!
//! QuAcK's GW references are all Hartree-Fock -- `RG0W0.f90` contains no
//! mention of `Vxc` -- so this file cannot be validated the way the rest of
//! Stage 1 was. Its tests therefore lean on an internal identity instead: the
//! assembled pieces must reproduce the SCF's own orbital energies,
//! `eps_p = <p|h|p> + <p|J|p> + a_x Sig_x(p) + <p|V_xc^DFA|p>`, which checks
//! every term at once against a number the SCF computed independently.

use anyhow::{bail, ensure, Result};
use ndarray::{Array2, ArrayView2};

use super::orbital_window::OrbitalWindow;
use crate::correlation::dft::RksResult;
use crate::hamiltonian::hartree_fock::build_fock_matrix_with_exact_exchange_fraction;

/// The pieces of the correction, kept separate because they are separately
/// meaningful and separately checkable.
#[derive(Clone, Debug)]
pub struct ExchangeCorrelationDiagonals {
    /// `Sig_x(p)`, the full exact-exchange self-energy, per active orbital.
    pub exchange_self_energy: Vec<f64>,
    /// `<p|V_xc^DFA|p>`, the semilocal part only.
    pub local_potential: Vec<f64>,
    /// The exact-exchange fraction already present in the reference.
    pub exact_exchange_fraction: f64,
}

impl ExchangeCorrelationDiagonals {
    /// `(1 - a_x) Sig_x - v_xc^DFA`, the shift the quasiparticle equation wants.
    pub fn static_shift(&self) -> Vec<f64> {
        self.exchange_self_energy
            .iter()
            .zip(&self.local_potential)
            .map(|(exchange, local)| {
                (1.0 - self.exact_exchange_fraction) * exchange - local
            })
            .collect()
    }
}

/// `<p|operator|p>` for every active orbital.
fn diagonal_in_active_orbitals(
    operator: ArrayView2<f64>,
    coefficients: &Array2<f64>,
    window: &OrbitalWindow,
) -> Vec<f64> {
    window
        .active_orbitals()
        .map(|orbital| {
            let column = coefficients.column(orbital);
            column.dot(&operator.dot(&column))
        })
        .collect()
}

/// Builds the exchange and local-potential diagonals from a converged
/// restricted Kohn-Sham result.
pub fn kohn_sham_diagonals(
    result: &RksResult,
    window: &OrbitalWindow,
) -> Result<ExchangeCorrelationDiagonals> {
    ensure!(result.range_separation.is_none(), "GW exchange subtraction for a range-separated reference is not yet supported");
    if !result.converged {
        bail!(
            "GW needs a converged reference; this Kohn-Sham calculation stopped after {} \
             iterations without meeting its tolerances",
            result.iterations
        );
    }
    let Some(ao_eris) = result.packed_ao_electron_repulsion_integrals.as_ref() else {
        bail!(
            "the Sig_x - v_xc correction needs the packed AO integrals to build the exact \
             exchange operator; this reference did not retain them"
        );
    };
    ensure!(
        window.total_orbitals() == result.molecular_orbitals.ncols(),
        "the orbital window covers {} orbitals but the reference has {}",
        window.total_orbitals(),
        result.molecular_orbitals.ncols()
    );

    // `build_fock_matrix_with_exact_exchange_fraction` returns `h + J - a K/2`.
    // With a zero core Hamiltonian and a unit fraction that is `J - K/2`, and
    // the SCF already holds `J`, so one traversal gives the exchange operator
    // `-K/2` -- which is exactly `Sig_x` for a closed shell.
    let aos = result.molecular_orbitals.nrows();
    let no_core = Array2::<f64>::zeros((aos, aos));
    let coulomb_and_exchange =
        build_fock_matrix_with_exact_exchange_fraction(&no_core, &result.density, ao_eris, 1.0)?;
    let exchange_operator = &coulomb_and_exchange - &result.coulomb_matrix;

    Ok(ExchangeCorrelationDiagonals {
        exchange_self_energy: diagonal_in_active_orbitals(
            exchange_operator.view(),
            &result.molecular_orbitals,
            window,
        ),
        local_potential: diagonal_in_active_orbitals(
            result.xc_matrix.view(),
            &result.molecular_orbitals,
            window,
        ),
        exact_exchange_fraction: result.exact_exchange_fraction,
    })
}

/// The `Sig_x - v_xc` shift for a restricted Kohn-Sham reference.
pub fn kohn_sham_static_shift(result: &RksResult, window: &OrbitalWindow) -> Result<Vec<f64>> {
    Ok(kohn_sham_diagonals(result, window)?.static_shift())
}
