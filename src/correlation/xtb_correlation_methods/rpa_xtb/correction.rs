use anyhow::Result;

use super::configurations::select_orbital_spaces;
use super::labels::canonical_orbital_labels;
use super::matrices::build_rpa_matrices;
use super::solver::{solve_rpa_spectrum, solve_tda_spectrum};
use super::spectrum::oscillator_strengths_from_approx_dipoles;
use super::transition_density::{lowdin_transition_charges, mulliken_transition_charges};
use super::types::{
    RpaKernelModel, RpaTransitionChargeDiagnostics, RpaXtbInput, RpaXtbOptions, RpaXtbResult,
    TdaXtbResult,
};

/// Compute the post-SCF RPA-xTB dynamic-correlation correction.
///
/// This is the high-level implementation of the method described in the
/// working-equation document. It starts from a converged xTB reference,
/// selects a closed-pair particle-hole active space, forms Lowdin transition
/// charges, builds the spin-adapted A and B matrices in the xTB monopole
/// approximation, solves the TDA and Casida RPA eigenvalue problems, and
/// evaluates the plasmonic correlation energy.
///
/// The function is deliberately written as a pure post-processing routine.
/// It does not modify the xTB density, orbital energies, or Fock matrix. This
/// matches the intended Stage 3a role: add dynamic correlation on top of an
/// already converged normal xTB calculation.
pub fn rpa_xtb_correction(input: RpaXtbInput<'_>, options: RpaXtbOptions) -> Result<RpaXtbResult> {
    let options = options.resolve_kernel_defaults();
    let spaces = select_orbital_spaces(&input, &options)?;
    let orbital_labels = canonical_orbital_labels(&input, input.occupations)?;
    let charges = transition_charges_for_model(&input, options.kernel_model)?;
    let diagnostics = transition_charge_diagnostics(
        &charges,
        &spaces.configurations,
        input.gamma_k,
        input.coefficients.ncols(),
    );

    let matrices = build_rpa_matrices(&input, &options, &charges, &spaces.configurations)?;
    let spectrum = solve_rpa_spectrum(&matrices.a, &matrices.b, &options)?;

    let correlation_energy = 0.5
        * spectrum
            .rpa
            .iter()
            .zip(spectrum.tda.iter())
            .map(|(rpa, tda)| rpa - tda)
            .sum::<f64>();
    let scaled_correlation_energy = options.energy_scale * correlation_energy;
    let corrected_energy = input.reference_energy + scaled_correlation_energy;
    let (tda_oscillator_strengths, rpa_oscillator_strengths) =
        if let Some(coords) = input.atom_coords_bohr {
            let tda_f = oscillator_strengths_from_approx_dipoles(
                input.overlap,
                input.coefficients,
                input.ao_to_atom,
                coords,
                &spaces.configurations,
                &spectrum.tda,
                &spectrum.tda_eigenvectors,
            )?;
            let rpa_f = oscillator_strengths_from_approx_dipoles(
                input.overlap,
                input.coefficients,
                input.ao_to_atom,
                coords,
                &spaces.configurations,
                &spectrum.rpa,
                &spectrum.rpa_transition_vectors,
            )?;
            (Some(tda_f), Some(rpa_f))
        } else {
            (None, None)
        };

    Ok(RpaXtbResult {
        reference_energy: input.reference_energy,
        correlation_energy,
        scaled_correlation_energy,
        corrected_energy,
        n_occupied: spaces.occupied.len(),
        n_virtual: spaces.virtuals.len(),
        n_singly_occupied: spaces.singly_occupied.len(),
        n_configurations: spaces.configurations.len(),
        active_energy_window_ev: options.active_energy_window_ev,
        exchange_fraction: options.exchange_fraction,
        response_kernel_scale: options.response_kernel_scale,
        atomic_hardness_source: options.atomic_hardness_source,
        kernel_model: options.kernel_model,
        use_multipole_kernel: options.use_multipole_kernel,
        multipole_lmax: options.multipole_lmax,
        multipole_exchange_eta: options.multipole_exchange_eta,
        charge_diagnostics: diagnostics,
        tda_energies: spectrum.tda,
        rpa_energies: spectrum.rpa,
        tda_eigenvectors: spectrum.tda_eigenvectors,
        rpa_transition_vectors: spectrum.rpa_transition_vectors,
        tda_oscillator_strengths,
        rpa_oscillator_strengths,
        orbital_labels,
        configurations: spaces.configurations,
        stability: spectrum.stability,
    })
}

/// Compute a TDA-only xTB spectrum using the same active space and kernels as RPA-xTB.
///
/// This is intended as a diagnostic fallback when full RPA is unstable. It does
/// not evaluate or substitute an RPA correlation energy.
pub fn tda_xtb_spectrum(input: RpaXtbInput<'_>, options: RpaXtbOptions) -> Result<TdaXtbResult> {
    let options = options.resolve_kernel_defaults();
    let spaces = select_orbital_spaces(&input, &options)?;
    let orbital_labels = canonical_orbital_labels(&input, input.occupations)?;
    let charges = transition_charges_for_model(&input, options.kernel_model)?;
    let diagnostics = transition_charge_diagnostics(
        &charges,
        &spaces.configurations,
        input.gamma_k,
        input.coefficients.ncols(),
    );

    let matrices = build_rpa_matrices(&input, &options, &charges, &spaces.configurations)?;
    let spectrum = solve_tda_spectrum(&matrices.a, &options)?;

    let tda_oscillator_strengths = if let Some(coords) = input.atom_coords_bohr {
        Some(oscillator_strengths_from_approx_dipoles(
            input.overlap,
            input.coefficients,
            input.ao_to_atom,
            coords,
            &spaces.configurations,
            &spectrum.tda,
            &spectrum.tda_eigenvectors,
        )?)
    } else {
        None
    };

    Ok(TdaXtbResult {
        reference_energy: input.reference_energy,
        n_occupied: spaces.occupied.len(),
        n_virtual: spaces.virtuals.len(),
        n_singly_occupied: spaces.singly_occupied.len(),
        n_configurations: spaces.configurations.len(),
        active_energy_window_ev: options.active_energy_window_ev,
        exchange_fraction: options.exchange_fraction,
        response_kernel_scale: options.response_kernel_scale,
        atomic_hardness_source: options.atomic_hardness_source,
        kernel_model: options.kernel_model,
        use_multipole_kernel: options.use_multipole_kernel,
        multipole_lmax: options.multipole_lmax,
        multipole_exchange_eta: options.multipole_exchange_eta,
        charge_diagnostics: diagnostics,
        tda_energies: spectrum.tda,
        tda_eigenvectors: spectrum.tda_eigenvectors,
        tda_oscillator_strengths,
        orbital_labels,
        configurations: spaces.configurations,
        min_tda_eigenvalue: spectrum.min_tda_eigenvalue,
    })
}

fn transition_charges_for_model(
    input: &RpaXtbInput<'_>,
    kernel_model: RpaKernelModel,
) -> Result<Vec<ndarray::Array2<f64>>> {
    match kernel_model {
        RpaKernelModel::LowdinJK => lowdin_transition_charges(
            input.overlap,
            input.coefficients,
            input.ao_to_atom,
            input.atom_labels.len(),
        ),
        RpaKernelModel::MullikenGamma => mulliken_transition_charges(
            input.overlap,
            input.coefficients,
            input.ao_to_atom,
            input.atom_labels.len(),
        ),
    }
}

fn transition_charge_diagnostics(
    charges: &[ndarray::Array2<f64>],
    configurations: &[super::types::RpaConfiguration],
    gamma: &ndarray::Array2<f64>,
    norb: usize,
) -> RpaTransitionChargeDiagnostics {
    let mut max_occ_virtual_sum_abs: f64 = 0.0;
    for cfg in configurations {
        let sum = charges
            .iter()
            .map(|atom_q| atom_q[(cfg.occupied, cfg.virtual_orbital)])
            .sum::<f64>();
        max_occ_virtual_sum_abs = max_occ_virtual_sum_abs.max(sum.abs());
    }

    let mut max_orbital_norm_deviation: f64 = 0.0;
    for p in 0..norb {
        let sum = charges.iter().map(|atom_q| atom_q[(p, p)]).sum::<f64>();
        max_orbital_norm_deviation = max_orbital_norm_deviation.max((sum - 1.0).abs());
    }

    let mut gamma_symmetry_error: f64 = 0.0;
    let n = gamma.nrows().min(gamma.ncols());
    for a in 0..n {
        for b in 0..n {
            gamma_symmetry_error = gamma_symmetry_error.max((gamma[(a, b)] - gamma[(b, a)]).abs());
        }
    }

    RpaTransitionChargeDiagnostics {
        max_occ_virtual_sum_abs,
        max_orbital_norm_deviation,
        gamma_symmetry_error,
    }
}
