use anyhow::{anyhow, Result};
use ndarray::Array2;

use super::super::multipole_kernel::{
    build_multipole_workspace, contract_multipole_value, MultipoleKernelOptions,
};

use super::transition_density::transition_integral;
use super::types::{RpaConfiguration, RpaKernelModel, RpaXtbInput, RpaXtbOptions, EV_TO_HARTREE};

pub(crate) struct RpaMatrices {
    pub(crate) a: Array2<f64>,
    pub(crate) b: Array2<f64>,
}

/// Build the spin-adapted RPA A and B matrices in the xTB monopole model.
///
/// The A matrix is the same object used by sTDA-xTB, augmented by the optional
/// diagonal localized-excitation correction. The B matrix adds the de-excitation
/// coupling that turns TDA into full RPA. All two-electron objects are evaluated
/// from atom-resolved transition charges and the supplied J and K kernels.
pub(crate) fn build_rpa_matrices(
    input: &RpaXtbInput<'_>,
    options: &RpaXtbOptions,
    charges: &[Array2<f64>],
    configurations: &[RpaConfiguration],
) -> Result<RpaMatrices> {
    if options.use_multipole_kernel {
        return build_multipole_matrices(input, options, configurations);
    }
    Ok(match options.kernel_model {
        RpaKernelModel::LowdinJK => {
            build_lowdin_jk_matrices(input, options, charges, configurations)
        }
        RpaKernelModel::MullikenGamma => {
            build_mulliken_gamma_matrices(input, charges, configurations)
        }
    })
}

fn build_multipole_matrices(
    input: &RpaXtbInput<'_>,
    options: &RpaXtbOptions,
    configurations: &[RpaConfiguration],
) -> Result<RpaMatrices> {
    let atom_coords_bohr = input.atom_coords_bohr.ok_or_else(|| {
        anyhow!("multipole-enhanced RPA/TDA requires atom coordinates in the RPA input")
    })?;
    let atom_multipoles = input.atom_multipoles.ok_or_else(|| {
        anyhow!("multipole-enhanced RPA/TDA requires exact atom-centered AO multipole matrices")
    })?;
    let kernel_options = MultipoleKernelOptions {
        lmax: options.multipole_lmax,
        lambda_dipole: options.multipole_lambda_dipole,
        lambda_quadrupole: options.multipole_lambda_quadrupole,
        distance_floor_bohr: options.multipole_distance_floor_bohr,
        exchange_alpha_inv_angstrom: options.multipole_exchange_alpha_inv_angstrom,
    };
    let coulomb_workspace = build_multipole_workspace(
        input.overlap,
        input.coefficients,
        input.ao_to_atom,
        atom_coords_bohr,
        input.gamma_k,
        Some(atom_multipoles),
        &kernel_options,
    )?;
    let exchange_workspace = if options.multipole_exchange_eta != 0.0 {
        Some(build_multipole_workspace(
            input.overlap,
            input.coefficients,
            input.ao_to_atom,
            atom_coords_bohr,
            input.gamma_j,
            Some(atom_multipoles),
            &kernel_options,
        )?)
    } else {
        None
    };

    let n = configurations.len();
    let mut a_mat = Array2::<f64>::zeros((n, n));
    let mut b_mat = Array2::<f64>::zeros((n, n));

    for (row, cfg_ia) in configurations.iter().enumerate() {
        let i = cfg_ia.occupied;
        let a = cfg_ia.virtual_orbital;
        for (col, cfg_jb) in configurations.iter().enumerate() {
            let j = cfg_jb.occupied;
            let b = cfg_jb.virtual_orbital;

            let coulomb_a = contract_multipole_value(
                &coulomb_workspace,
                atom_coords_bohr,
                &kernel_options,
                i,
                a,
                j,
                b,
                false,
            );
            let coulomb_b = contract_multipole_value(
                &coulomb_workspace,
                atom_coords_bohr,
                &kernel_options,
                i,
                a,
                b,
                j,
                false,
            );
            let exchange_a = exchange_workspace.as_ref().map_or(0.0, |workspace| {
                -options.multipole_exchange_eta
                    * contract_multipole_value(
                        workspace,
                        atom_coords_bohr,
                        &kernel_options,
                        i,
                        j,
                        a,
                        b,
                        true,
                    )
            });
            let exchange_b = exchange_workspace.as_ref().map_or(0.0, |workspace| {
                -options.multipole_exchange_eta
                    * contract_multipole_value(
                        workspace,
                        atom_coords_bohr,
                        &kernel_options,
                        i,
                        b,
                        a,
                        j,
                        true,
                    )
            });

            let mut a_value = 2.0 * coulomb_a + exchange_a;
            if i == j && a == b {
                a_value += cfg_ia.energy_gap;
                if options.apply_delta_k_correction {
                    a_value += delta_k_correction(coulomb_a, options);
                }
            }

            a_mat[(row, col)] = a_value;
            b_mat[(row, col)] = 2.0 * coulomb_b + exchange_b;
        }
    }

    symmetrize(&mut a_mat);
    symmetrize(&mut b_mat);

    Ok(RpaMatrices { a: a_mat, b: b_mat })
}

fn build_lowdin_jk_matrices(
    input: &RpaXtbInput<'_>,
    options: &RpaXtbOptions,
    charges: &[Array2<f64>],
    configurations: &[RpaConfiguration],
) -> RpaMatrices {
    let n = configurations.len();
    let mut a_mat = Array2::<f64>::zeros((n, n));
    let mut b_mat = Array2::<f64>::zeros((n, n));

    for (row, cfg_ia) in configurations.iter().enumerate() {
        let i = cfg_ia.occupied;
        let a = cfg_ia.virtual_orbital;
        for (col, cfg_jb) in configurations.iter().enumerate() {
            let j = cfg_jb.occupied;
            let b = cfg_jb.virtual_orbital;

            let vc = transition_integral(charges, i, a, j, b, input.gamma_k);
            let vx = transition_integral(charges, i, j, a, b, input.gamma_j);
            let bx = transition_integral(charges, i, b, a, j, input.gamma_k);

            let mut a_value = 2.0 * vc - vx;
            if i == j && a == b {
                a_value += cfg_ia.energy_gap;
                if options.apply_delta_k_correction {
                    a_value += delta_k_correction(vc, options);
                }
            }

            a_mat[(row, col)] = a_value;
            b_mat[(row, col)] = 2.0 * vc - options.exchange_fraction * bx;
        }
    }

    symmetrize(&mut a_mat);
    symmetrize(&mut b_mat);

    RpaMatrices { a: a_mat, b: b_mat }
}

fn build_mulliken_gamma_matrices(
    input: &RpaXtbInput<'_>,
    charges: &[Array2<f64>],
    configurations: &[RpaConfiguration],
) -> RpaMatrices {
    let n = configurations.len();
    let natoms = charges.len();
    let mut q = Array2::<f64>::zeros((n, natoms));
    for (row, cfg) in configurations.iter().enumerate() {
        for atom in 0..natoms {
            q[(row, atom)] = charges[atom][(cfg.occupied, cfg.virtual_orbital)];
        }
    }

    // Factorized DFTB/TD-DFTB contraction: K = Q gamma Q^T.
    // This avoids evaluating an atom-pair contraction separately for every
    // particle-hole pair pair and is the same computational idea used in DFTB+.
    let coupling = q.dot(input.gamma_k).dot(&q.t()) * 2.0;
    let mut a_mat = coupling.clone();
    let b_mat = coupling;
    for (idx, cfg) in configurations.iter().enumerate() {
        a_mat[(idx, idx)] += cfg.energy_gap;
    }
    symmetrize(&mut a_mat);
    let mut b_sym = b_mat;
    symmetrize(&mut b_sym);
    RpaMatrices { a: a_mat, b: b_sym }
}

fn delta_k_correction(exchange_like_self: f64, options: &RpaXtbOptions) -> f64 {
    let delta_max = options.delta_k_max_ev * EV_TO_HARTREE;
    let sigma = options.delta_k_sigma_ev * EV_TO_HARTREE;
    if sigma <= 0.0 {
        return 0.0;
    }
    delta_max / (1.0 + (exchange_like_self.abs() / sigma).powi(4))
}

fn symmetrize(a: &mut Array2<f64>) {
    let n = a.nrows();
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = avg;
            a[(j, i)] = avg;
        }
    }
}
