//! The `Sig_x - v_xc` correction for an open-shell Kohn-Sham reference.
//!
//! Per spin, and with the exchange operator built from that spin's density
//! alone:
//!
//! ```text
//! shift_s(p) = (1 - a_x) Sig_x^s(p) - <p| V_xc^s |p>,   Sig_x^s = -K[P_s]
//! ```
//!
//! # The factor that differs from the restricted case
//!
//! A restricted exchange operator is `-K[P]/2` with `P` the spin-summed
//! density; an unrestricted one is `-K[P_s]` with the density of that spin
//! alone. The two agree for a closed shell, where `P = 2 P_s`, which is worth
//! noticing because writing the restricted expression here with the
//! spin-resolved density would be wrong by a factor of two -- and a factor of
//! two on `Sig_x` is tens of electronvolts.
//!
//! Both are obtained the same way: build `J + a_x Sig_x` and `J` with the same
//! traversal and subtract. The open-shell builder returns both spins at once,
//! so this costs two passes rather than four.

use anyhow::{bail, ensure, Result};
use ndarray::Array2;

use super::orbital_window::OrbitalWindow;
use super::vxc_correction::ExchangeCorrelationDiagonals;
use crate::correlation::dft::UksResult;
use crate::hamiltonian::hartree_fock::build_open_shell_focks_with_exact_exchange_fraction;

/// `<p|operator|p>` for every active orbital of one spin.
fn diagonal_in_active_orbitals(
    operator: &Array2<f64>,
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

/// Exchange and local-potential diagonals for both spin channels.
pub fn unrestricted_kohn_sham_diagonals(
    result: &UksResult,
    windows: &[OrbitalWindow; 2],
) -> Result<[ExchangeCorrelationDiagonals; 2]> {
    ensure!(result.range_separation.is_none(), "GW exchange subtraction for a range-separated reference is not yet supported");
    if !result.converged {
        bail!(
            "GW needs a converged reference; this unrestricted Kohn-Sham calculation stopped \
             after {} iterations without meeting its tolerances",
            result.iterations
        );
    }
    let Some(ao_eris) = result.packed_ao_electron_repulsion_integrals.as_ref() else {
        bail!(
            "the Sig_x - v_xc correction needs the packed AO integrals to build the exact \
             exchange operator; this reference did not retain them"
        );
    };
    let orbitals = result.alpha_molecular_orbitals.ncols();
    for spin in 0..2 {
        ensure!(
            windows[spin].total_orbitals() == orbitals,
            "the spin-{spin} window covers {} orbitals but the reference has {orbitals}",
            windows[spin].total_orbitals()
        );
    }

    let aos = result.alpha_molecular_orbitals.nrows();
    let no_core = Array2::<f64>::zeros((aos, aos));
    // `a_x = 1` gives `J[P_total] + Sig_x^s`; `a_x = 0` gives `J[P_total]`
    // twice. The difference is the exchange operator of each spin.
    let (with_exchange_alpha, with_exchange_beta) =
        build_open_shell_focks_with_exact_exchange_fraction(
            &no_core,
            &result.alpha_density,
            &result.beta_density,
            ao_eris,
            1.0,
        )?;
    let (coulomb_only, _) = build_open_shell_focks_with_exact_exchange_fraction(
        &no_core,
        &result.alpha_density,
        &result.beta_density,
        ao_eris,
        0.0,
    )?;

    let exchange = [
        &with_exchange_alpha - &coulomb_only,
        &with_exchange_beta - &coulomb_only,
    ];
    let coefficients = [
        &result.alpha_molecular_orbitals,
        &result.beta_molecular_orbitals,
    ];
    let local = [&result.alpha_xc_matrix, &result.beta_xc_matrix];

    Ok([
        ExchangeCorrelationDiagonals {
            exchange_self_energy: diagonal_in_active_orbitals(
                &exchange[0],
                coefficients[0],
                &windows[0],
            ),
            local_potential: diagonal_in_active_orbitals(local[0], coefficients[0], &windows[0]),
            exact_exchange_fraction: result.exact_exchange_fraction,
        },
        ExchangeCorrelationDiagonals {
            exchange_self_energy: diagonal_in_active_orbitals(
                &exchange[1],
                coefficients[1],
                &windows[1],
            ),
            local_potential: diagonal_in_active_orbitals(local[1], coefficients[1], &windows[1]),
            exact_exchange_fraction: result.exact_exchange_fraction,
        },
    ])
}

/// The per-spin `Sig_x - v_xc` shift.
pub fn unrestricted_kohn_sham_static_shift(
    result: &UksResult,
    windows: &[OrbitalWindow; 2],
) -> Result<[Vec<f64>; 2]> {
    let diagonals = unrestricted_kohn_sham_diagonals(result, windows)?;
    Ok([diagonals[0].static_shift(), diagonals[1].static_shift()])
}
