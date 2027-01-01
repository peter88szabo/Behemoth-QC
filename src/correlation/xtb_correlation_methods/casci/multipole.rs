//! Multipole-enhanced active interaction builder for xTB-CASCI.
//!
//! CAS-CI and RPA/TDA share the same multipole-kernel implementation. When
//! exact atom-centered AO multipole matrices are supplied, they are used for the
//! transition multipoles. The legacy overlap-partition approximation remains as
//! a compatibility fallback for callers that only have xTB overlap data.

use anyhow::{ensure, Result};
use ndarray::{Array2, Array4};

use super::super::multipole_kernel::{
    build_multipole_workspace, contract_multipole_value, local_atom_weights, symmetrize_tensor,
    MultipoleKernelOptions,
};

#[derive(Debug, Clone)]
pub struct MultipoleCasciOptions {
    pub lmax: usize,
    pub lambda_dipole: f64,
    pub lambda_quadrupole: f64,
    pub distance_floor_bohr: f64,
    pub exchange_eta: f64,
    pub exchange_alpha_inv_angstrom: f64,
    pub pair_eta: f64,
    pub local_u: f64,
    pub symmetrize: bool,
}

impl Default for MultipoleCasciOptions {
    fn default() -> Self {
        Self {
            lmax: 2,
            lambda_dipole: 1.0,
            lambda_quadrupole: 1.0,
            distance_floor_bohr: 1.0e-4,
            exchange_eta: 0.0,
            exchange_alpha_inv_angstrom: 2.0,
            pair_eta: 0.0,
            local_u: 0.0,
            symmetrize: true,
        }
    }
}

impl MultipoleCasciOptions {
    fn kernel_options(&self) -> MultipoleKernelOptions {
        MultipoleKernelOptions {
            lmax: self.lmax,
            lambda_dipole: self.lambda_dipole,
            lambda_quadrupole: self.lambda_quadrupole,
            distance_floor_bohr: self.distance_floor_bohr,
            exchange_alpha_inv_angstrom: self.exchange_alpha_inv_angstrom,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ImprovedActiveInteraction {
    pub total: Array4<f64>,
    pub coulomb: Array4<f64>,
    pub exchange: Array4<f64>,
    pub pair: Array4<f64>,
    pub local: Array4<f64>,
    pub q_multipole: Array4<f64>,
    pub t_multipole: Array4<f64>,
}

pub fn build_multipole_enhanced_interaction(
    overlap: &Array2<f64>,
    active_coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
    gamma_atom: &Array2<f64>,
    options: &MultipoleCasciOptions,
) -> Result<Array4<f64>> {
    Ok(build_improved_active_interaction(
        overlap,
        active_coefficients,
        ao_to_atom,
        atom_coords_bohr,
        gamma_atom,
        options,
    )?
    .total)
}

pub fn build_multipole_enhanced_interaction_with_ao_multipoles(
    overlap: &Array2<f64>,
    active_coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
    gamma_atom: &Array2<f64>,
    atom_multipoles: &[Vec<Array2<f64>>],
    options: &MultipoleCasciOptions,
) -> Result<Array4<f64>> {
    Ok(build_improved_active_interaction_with_ao_multipoles(
        overlap,
        active_coefficients,
        ao_to_atom,
        atom_coords_bohr,
        gamma_atom,
        Some(atom_multipoles),
        options,
    )?
    .total)
}

pub fn build_improved_active_interaction(
    overlap: &Array2<f64>,
    active_coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
    gamma_atom: &Array2<f64>,
    options: &MultipoleCasciOptions,
) -> Result<ImprovedActiveInteraction> {
    build_improved_active_interaction_with_ao_multipoles(
        overlap,
        active_coefficients,
        ao_to_atom,
        atom_coords_bohr,
        gamma_atom,
        None,
        options,
    )
}

pub fn build_improved_active_interaction_with_ao_multipoles(
    overlap: &Array2<f64>,
    active_coefficients: &Array2<f64>,
    ao_to_atom: &[usize],
    atom_coords_bohr: &[[f64; 3]],
    gamma_atom: &Array2<f64>,
    atom_multipoles: Option<&[Vec<Array2<f64>>]>,
    options: &MultipoleCasciOptions,
) -> Result<ImprovedActiveInteraction> {
    let (nao, nact) = active_coefficients.dim();
    ensure!(
        overlap.dim() == (nao, nao),
        "overlap shape mismatch in multipole CASCI builder"
    );
    ensure!(
        ao_to_atom.len() >= nao,
        "AO-to-atom map is too short in multipole CASCI builder"
    );
    let natoms = atom_coords_bohr.len();
    ensure!(
        gamma_atom.dim() == (natoms, natoms),
        "gamma matrix shape mismatch in multipole CASCI builder"
    );
    ensure!(
        options.lmax <= 2,
        "multipole CASCI builder currently supports lmax up to 2"
    );

    let kernel_options = options.kernel_options();
    let workspace = build_multipole_workspace(
        overlap,
        active_coefficients,
        ao_to_atom,
        atom_coords_bohr,
        gamma_atom,
        atom_multipoles,
        &kernel_options,
    )?;
    let local_weights = local_atom_weights(overlap, active_coefficients, ao_to_atom, natoms)?;

    let mut coulomb = Array4::<f64>::zeros((nact, nact, nact, nact));
    let mut exchange = Array4::<f64>::zeros((nact, nact, nact, nact));
    let mut pair = Array4::<f64>::zeros((nact, nact, nact, nact));
    let mut local = Array4::<f64>::zeros((nact, nact, nact, nact));

    for p in 0..nact {
        for qorb in 0..nact {
            for r in 0..nact {
                for s in 0..nact {
                    coulomb[(p, qorb, r, s)] = contract_multipole_value(
                        &workspace,
                        atom_coords_bohr,
                        &kernel_options,
                        p,
                        qorb,
                        r,
                        s,
                        false,
                    );

                    if options.exchange_eta != 0.0 {
                        let raw_exchange = contract_multipole_value(
                            &workspace,
                            atom_coords_bohr,
                            &kernel_options,
                            p,
                            r,
                            qorb,
                            s,
                            true,
                        );
                        exchange[(p, qorb, r, s)] = -options.exchange_eta * raw_exchange;
                    }

                    if options.local_u != 0.0 {
                        let mut value = 0.0;
                        for a in 0..natoms {
                            value += local_weights[(a, p)]
                                * local_weights[(a, qorb)]
                                * local_weights[(a, r)]
                                * local_weights[(a, s)];
                        }
                        local[(p, qorb, r, s)] = options.local_u * value;
                    }
                }
            }
        }
    }

    if options.pair_eta != 0.0 {
        for p in 0..nact {
            for q in 0..nact {
                pair[(p, p, q, q)] += options.pair_eta
                    * contract_multipole_value(
                        &workspace,
                        atom_coords_bohr,
                        &kernel_options,
                        p,
                        p,
                        q,
                        q,
                        false,
                    );
            }
        }
    }

    if options.symmetrize {
        symmetrize_tensor(&mut coulomb);
        symmetrize_tensor(&mut exchange);
        symmetrize_tensor(&mut pair);
        symmetrize_tensor(&mut local);
    }

    let mut total = Array4::<f64>::zeros((nact, nact, nact, nact));
    for p in 0..nact {
        for q in 0..nact {
            for r in 0..nact {
                for s in 0..nact {
                    total[(p, q, r, s)] = coulomb[(p, q, r, s)]
                        + exchange[(p, q, r, s)]
                        + pair[(p, q, r, s)]
                        + local[(p, q, r, s)];
                }
            }
        }
    }
    if options.symmetrize {
        symmetrize_tensor(&mut total);
    }

    Ok(ImprovedActiveInteraction {
        total,
        coulomb,
        exchange,
        pair,
        local,
        q_multipole: workspace.q_multipole,
        t_multipole: workspace.t_multipole,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lmax_zero_recovers_nonzero_monopole_tensor() -> Result<()> {
        let overlap = Array2::eye(2);
        let coeff = Array2::eye(2);
        let gamma = Array2::from_elem((2, 2), 0.5);
        let v = build_multipole_enhanced_interaction(
            &overlap,
            &coeff,
            &[0, 1],
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            &gamma,
            &MultipoleCasciOptions {
                lmax: 0,
                ..MultipoleCasciOptions::default()
            },
        )?;
        assert!(v[(0, 0, 1, 1)].abs() > 1.0e-12);
        Ok(())
    }

    #[test]
    fn exact_ao_multipoles_can_be_used() -> Result<()> {
        let overlap = Array2::eye(2);
        let coeff = Array2::eye(2);
        let gamma = Array2::from_elem((2, 2), 0.5);
        let exact = vec![vec![overlap.clone()], vec![overlap.clone()]];
        let interaction = build_improved_active_interaction_with_ao_multipoles(
            &overlap,
            &coeff,
            &[0, 1],
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            &gamma,
            Some(&exact),
            &MultipoleCasciOptions {
                lmax: 0,
                ..MultipoleCasciOptions::default()
            },
        )?;
        assert!((interaction.q_multipole[(0, 0, 0, 0)] - 1.0).abs() < 1.0e-12);
        Ok(())
    }

    #[test]
    fn component_tensors_sum_to_total() -> Result<()> {
        let overlap = Array2::eye(2);
        let coeff = Array2::eye(2);
        let gamma = Array2::from_elem((2, 2), 0.5);
        let interaction = build_improved_active_interaction(
            &overlap,
            &coeff,
            &[0, 1],
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            &gamma,
            &MultipoleCasciOptions {
                lmax: 1,
                exchange_eta: 0.25,
                pair_eta: 0.1,
                local_u: 0.2,
                ..MultipoleCasciOptions::default()
            },
        )?;
        for p in 0..2 {
            for q in 0..2 {
                for r in 0..2 {
                    for s in 0..2 {
                        let sum = interaction.coulomb[(p, q, r, s)]
                            + interaction.exchange[(p, q, r, s)]
                            + interaction.pair[(p, q, r, s)]
                            + interaction.local[(p, q, r, s)];
                        assert!((interaction.total[(p, q, r, s)] - sum).abs() < 1.0e-12);
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn symmetrization_enforces_permutation_relations() -> Result<()> {
        let overlap = Array2::eye(2);
        let coeff = Array2::eye(2);
        let gamma = Array2::from_elem((2, 2), 0.5);
        let interaction = build_improved_active_interaction(
            &overlap,
            &coeff,
            &[0, 1],
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            &gamma,
            &MultipoleCasciOptions::default(),
        )?;
        let v = &interaction.total;
        for p in 0..2 {
            for q in 0..2 {
                for r in 0..2 {
                    for s in 0..2 {
                        assert!((v[(p, q, r, s)] - v[(q, p, s, r)]).abs() < 1.0e-12);
                        assert!((v[(p, q, r, s)] - v[(r, s, p, q)]).abs() < 1.0e-12);
                    }
                }
            }
        }
        Ok(())
    }
}
