//! Spin-separated-charge UHF GFN1-xTB SCF solvers.

use anyhow::{bail, Result};

use crate::molecule::{DiisError, InitialGuess, Molecule, ScfMixer};
use crate::numeric::linalg::{
    array2_to_vec2, commutator_error_array2, flatten_array2_row_major, symmetrize_in_place_array2,
    unflatten_square_array2, Backend, LinAlg,
};
use crate::properties::PopulationAnalysisInput;
use crate::solver::broyden::Broyden;
use crate::solver::diis::Diis;
use crate::solver::fermi::fermi_occupations;

use super::core::{
    atom_core_charges_from_xtb_mol, atom_multipole_matrices_array2,
    build_xtb_mol_from_molecule_unrestricted, damp_charges, dipole_matrices_array2, dot_mat_array2,
    fock_matrix_array2, gamma_matrix_array2, grimme_shell_charge_guess, overlap_matrix_array2,
    rmsdq, update_dists, Distances,
};
use super::gfn1::*;
use super::scf_common::{
    apply_level_shift_array2, print_scf_cycle, print_scf_header, scf_convergence,
    spin_separated_energy_components, sum_vectors, ScfAccelerator, XtbGeneralizedEigenSolver,
};
use super::{XtbEnergy, XtbParams};

/// UHF GFN1-xTB energy + analytic gradient (Hartree, Hartree/bohr).
///
/// Note:
/// - For SCF-type energies with a variational UHF solution, stationarity
///   w.r.t. orbital rotations removes explicit CPHF/Z-vector response terms.
/// - Uses spin-resolved energy-weighted densities for the Pulay term and
///   combines alpha/beta contributions for charge-response terms.
pub fn gfn1_energy_gradient_spin_separated_charge_uhf(
    m: &Molecule,
    params: &XtbParams,
    verbosity: u8,
) -> Result<(XtbEnergy, Vec<f64>)> {
    gfn1_energy_gradient_spin_separated_charge_uhf_with_restart(m, params, verbosity, None)
}

pub fn gfn1_energy_gradient_spin_separated_charge_uhf_with_restart(
    m: &Molecule,
    params: &XtbParams,
    verbosity: u8,
    restart: Option<&XtbScfRestart>,
) -> Result<(XtbEnergy, Vec<f64>)> {
    let mol = build_xtb_mol_from_molecule_unrestricted(m, params)?;
    let nx = mol.nat * 3;
    let mut d = Distances {
        rab: vec![0.0f64; mol.nat * mol.nat],
        r2: vec![0.0f64; mol.nat * mol.nat],
    };
    update_dists(&mol.x_bohr, &mut d);

    let e_rep = repulsion_e(&mol, &d, params);
    let cns = coordination_numbers(&mol, &d, params);
    if verbosity > 1 {
        println!("Coord numbers: {cns:?}");
    }
    let e_disp = dispersion_e(&mol, &d, params, &cns);

    let linalg = LinAlg::new(Backend::Auto)?;

    let smat_a = overlap_matrix_array2(&mol);
    let dipoles = (m.method.xtb_dipole_matrices || m.method.elec_field != [0.0; 3])
        .then(|| dipole_matrices_array2(&mol, &[0.0, 0.0, 0.0]));
    let (h0_a, h_al) = zeroth_order_hamiltonian_array2_with_dipoles(
        &mol,
        &d,
        params,
        &cns,
        &smat_a,
        m.method.elec_field,
        dipoles.as_ref(),
    );
    let gmat_a = gamma_matrix_array2(&mol, &d);

    let mut eigensolver = XtbGeneralizedEigenSolver::new(&smat_a, 1e-10)?;

    let (na, nb) = solve_nalpha_nbeta(mol.nelec, m.multi)?;
    if na + nb != mol.nelec as usize {
        bail!("nalpha+nbeta != nelec ({}+{} != {})", na, nb, mol.nelec);
    }

    let (mo_energies_init, c0_a) = {
        let (e, c) = eigensolver.solve(&h0_a, 1)?;
        (e.to_vec(), c)
    };
    let mut mo_energies_alpha = mo_energies_init.clone();
    let mut mo_energies_beta = mo_energies_init.clone();
    let mut occ_a = vec![0.0f64; mol.nbf];
    let mut occ_b = vec![0.0f64; mol.nbf];
    let mut c_a = c0_a.clone();
    let mut c_b = c0_a.clone();
    let mut p_a = if m.method.elec_temp > 0.0 {
        occ_a = fermi_occupations(&mo_energies_alpha, na as f64, m.method.elec_temp)?;
        super::core::density_matrix_from_c_with_occ_array2(&c_a, &occ_a)
    } else {
        for i in 0..na {
            occ_a[i] = 1.0;
        }
        super::core::density_matrix_from_c_with_occ_array2(&c_a, &occ_a)
    };
    let mut p_b = if m.method.elec_temp > 0.0 {
        occ_b = fermi_occupations(&mo_energies_beta, nb as f64, m.method.elec_temp)?;
        super::core::density_matrix_from_c_with_occ_array2(&c_b, &occ_b)
    } else {
        for i in 0..nb {
            occ_b[i] = 1.0;
        }
        super::core::density_matrix_from_c_with_occ_array2(&c_b, &occ_b)
    };

    let mut qsh_a = vec![0.0f64; mol.nshell];
    let mut oqsh_a = vec![0.0f64; mol.nshell];
    let mut qat_a = vec![0.0f64; mol.nat];
    let mut oqat_a = vec![0.0f64; mol.nat];

    let mut qsh_b = vec![0.0f64; mol.nshell];
    let mut oqsh_b = vec![0.0f64; mol.nshell];
    let mut qat_b = vec![0.0f64; mol.nat];
    let mut oqat_b = vec![0.0f64; mol.nat];
    if let Some(restart) = restart {
        let nelec = (na + nb) as f64;
        let alpha_scale = if nelec > 0.0 { na as f64 / nelec } else { 0.5 };
        let beta_scale = if nelec > 0.0 { nb as f64 / nelec } else { 0.5 };
        restart.assign_spin_charges(
            &mol,
            alpha_scale,
            beta_scale,
            &mut qsh_a,
            &mut qat_a,
            &mut qsh_b,
            &mut qat_b,
        )?;
    } else if m.method.initial_guess == InitialGuess::Grimme {
        let (qsh_guess, qat_guess) = grimme_shell_charge_guess(&mol, m.charge as f64);
        for i in 0..mol.nshell {
            qsh_a[i] = 0.5 * qsh_guess[i];
            qsh_b[i] = 0.5 * qsh_guess[i];
        }
        for i in 0..mol.nat {
            qat_a[i] = 0.5 * qat_guess[i];
            qat_b[i] = 0.5 * qat_guess[i];
        }
    }

    let mut ehamil = 0.0;
    let mut ehamilold = 0.0;
    let mut e1 = 0.0;
    let mut e2 = 0.0;
    let mut e3 = 0.0;
    let ethresh = m.method.scf_energy_threshold;
    let qconv = m.method.scf_charge_threshold;
    let mut final_energy_change = f64::INFINITY;
    let mut final_charge_rms = f64::INFINITY;
    let maxscfcycles = m.method.max_scf_cycles;
    let mut accelerator_a = ScfAccelerator::new(&m.method, mol.nshell)?;
    let mut accelerator_b = ScfAccelerator::new(&m.method, mol.nshell)?;
    print_scf_header(verbosity);

    let mut converged = false;
    let mut scf_iterations = 0usize;
    for iter in 1..=maxscfcycles {
        update_shell_atom_charges_spin_array2(
            &mol,
            &p_a,
            &smat_a,
            &mut qsh_a,
            &mut qat_a,
            &mut oqsh_a,
            &mut oqat_a,
        );
        update_shell_atom_charges_spin_array2(
            &mol,
            &p_b,
            &smat_a,
            &mut qsh_b,
            &mut qat_b,
            &mut oqsh_b,
            &mut oqat_b,
        );
        ehamilold = ehamil;

        let qsh_tot = sum_vectors(&qsh_a, &qsh_b);
        let oqsh_tot = sum_vectors(&oqsh_a, &oqsh_b);
        let scf_e = spin_separated_energy_components(
            &mol, &p_a, &p_b, &h0_a, &gmat_a, &qsh_a, &qsh_b, &qat_a, &qat_b,
        );
        e1 = scf_e.e1;
        e2 = scf_e.e2;
        e3 = scf_e.e3;
        ehamil = scf_e.e_elec;
        print_scf_cycle(verbosity, iter, scf_e, ehamilold);
        let convergence = scf_convergence(ehamil, ehamilold, &qsh_tot, &oqsh_tot, ethresh, qconv);
        final_energy_change = convergence.delta_energy;
        final_charge_rms = convergence.charge_rms;
        if convergence.converged {
            if verbosity > 0 {
                println!("Convergence reached");
            }
            converged = true;
            scf_iterations = iter;
            break;
        }

        let f_a = accelerator_a.mix_charges_and_fock(
            iter, &linalg, &mol, &smat_a, &h0_a, &gmat_a, &p_a, &mut qsh_a, &mut qat_a, &oqsh_a,
            &oqat_a,
        )?;
        let f_b = accelerator_b.mix_charges_and_fock(
            iter, &linalg, &mol, &smat_a, &h0_a, &gmat_a, &p_b, &mut qsh_b, &mut qat_b, &oqsh_b,
            &oqat_b,
        )?;

        let f_a_diag = apply_level_shift_array2(&f_a, &smat_a, &c_a, na, m.method.level_shift);
        let f_b_diag = apply_level_shift_array2(&f_b, &smat_a, &c_b, nb, m.method.level_shift);
        let (e_a, c_a_new) = eigensolver.solve(&f_a_diag, 1)?;
        let (e_b, c_b_new) = eigensolver.solve(&f_b_diag, 1)?;
        mo_energies_alpha = e_a.to_vec();
        mo_energies_beta = e_b.to_vec();
        c_a = c_a_new;
        c_b = c_b_new;
        p_a = if m.method.elec_temp > 0.0 {
            occ_a = fermi_occupations(&mo_energies_alpha, na as f64, m.method.elec_temp)?;
            super::core::density_matrix_from_c_with_occ_array2(&c_a, &occ_a)
        } else {
            occ_a.fill(0.0);
            for i in 0..na {
                occ_a[i] = 1.0;
            }
            super::core::density_matrix_from_c_with_occ_array2(&c_a, &occ_a)
        };
        p_b = if m.method.elec_temp > 0.0 {
            occ_b = fermi_occupations(&mo_energies_beta, nb as f64, m.method.elec_temp)?;
            super::core::density_matrix_from_c_with_occ_array2(&c_b, &occ_b)
        } else {
            occ_b.fill(0.0);
            for i in 0..nb {
                occ_b[i] = 1.0;
            }
            super::core::density_matrix_from_c_with_occ_array2(&c_b, &occ_b)
        };
    }

    if !converged {
        bail!("SCF did not converge in {maxscfcycles} cycles");
    }

    let ao_to_atom = ao_to_atom_from_xtb_mol(&mol);
    let atom_labels = m.atom.iter().map(|a| a.element.clone()).collect::<Vec<_>>();
    let atom_core_z = atom_core_charges_from_xtb_mol(&mol);
    let e_total = ehamil + e_rep + e_disp + nuclear_field_energy(&mol, m.method.elec_field);
    let thermal =
        electronic_thermal_correction(m.method.elec_temp, &occ_a, &occ_b, ehamil, e_total);
    let scf_data = Some(PopulationAnalysisInput {
        overlap: smat_a.clone(),
        p_alpha: p_a.clone(),
        p_beta: p_b.clone(),
        ao_to_atom: ao_to_atom.clone(),
        atom_labels: atom_labels.clone(),
        atom_z: m.atom.iter().map(|a| a.nproton as f64).collect(),
        atom_core_z: Some(atom_core_z.clone()),
        mo_energies: Some(mo_energies_alpha.clone()),
        atom_coords_bohr: mol.x_bohr.clone(),
        dipole_x: dipoles.as_ref().map(|matrices| matrices[0].clone()),
        dipole_y: dipoles.as_ref().map(|matrices| matrices[1].clone()),
        dipole_z: dipoles.as_ref().map(|matrices| matrices[2].clone()),
    });
    let final_fock_alpha = fock_matrix_array2(&mol, &smat_a, &h0_a, &gmat_a, &qsh_a, &qat_a);
    let final_fock_beta = fock_matrix_array2(&mol, &smat_a, &h0_a, &gmat_a, &qsh_b, &qat_b);
    let gamma_atom = atom_gamma_from_xtb_mol(&mol, &gmat_a);
    let wavefunction = Some(XtbWavefunction {
        overlap: smat_a.clone(),
        ao_to_atom,
        atom_labels,
        atom_coords_bohr: mol.x_bohr.clone(),
        ao_kinds: ao_angular_kinds_from_xtb_mol(&mol),
        h0: h0_a.clone(),
        fock_alpha: final_fock_alpha,
        fock_beta: final_fock_beta,
        gamma_atom,
        atom_multipoles: m
            .method
            .xtb_atom_multipoles
            .then(|| atom_multipole_matrices_array2(&mol, 2)),
        c_alpha: c_a.clone(),
        c_beta: c_b.clone(),
        occ_alpha: occ_a.clone(),
        occ_beta: occ_b.clone(),
        mo_energies_alpha: mo_energies_alpha.clone(),
        mo_energies_beta: mo_energies_beta.clone(),
    });

    // Convert back to Vec2 once for downstream gradient code.
    let smat = array2_to_vec2(&smat_a);
    let h0 = array2_to_vec2(&h0_a);
    let gmat = array2_to_vec2(&gmat_a);
    let p_a = array2_to_vec2(&p_a);
    let p_b = array2_to_vec2(&p_b);

    let mut p_tot = vec![vec![0.0f64; mol.nbf]; mol.nbf];
    for i in 0..mol.nbf {
        for j in 0..mol.nbf {
            p_tot[i][j] = p_a[i][j] + p_b[i][j];
        }
    }
    let qsh_tot = sum_vectors(&qsh_a, &qsh_b);
    let qat_tot = sum_vectors(&qat_a, &qat_b);

    let energy = XtbEnergy {
        e_total,
        e_elec: ehamil,
        e1,
        e2,
        e3,
        e_rep,
        e_disp,
        embedding_energy: 0.0,
        point_charge_gradient: None,
        thermal,
        charges_atom: qat_tot.clone(),
        charges_shell: qsh_tot.clone(),
        spin_charges: Some(XtbSpinCharges {
            charges_atom_alpha: qat_a.clone(),
            charges_shell_alpha: qsh_a.clone(),
            charges_atom_beta: qat_b.clone(),
            charges_shell_beta: qsh_b.clone(),
        }),
        mo_energies: mo_energies_alpha.clone(),
        scf_iterations,
        scf_report: scf_report_from_method(
            &m.method,
            restart,
            scf_iterations,
            final_energy_change,
            final_charge_rms,
        ),
        scf_data,
        wavefunction,
    };

    let epsmat_a = array2_to_vec2(&epsmat_from_c_array2_with_occ(
        &c_a,
        &mo_energies_alpha,
        &occ_a,
    ));
    let epsmat_b = array2_to_vec2(&epsmat_from_c_array2_with_occ(
        &c_b,
        &mo_energies_beta,
        &occ_b,
    ));
    let mut grad = vec![0.0f64; nx];
    repulsion_grad(&mol, &d, params, &mut grad);
    let cng = coordination_numbers_grad(&mol, &d, params);
    dispersion_energy_grad(&mol, &d, params, &cns, &cng, &mut grad);

    let mut qshg_a = vec![0.0f64; mol.nshell * nx];
    orthog_charge_e1a_gradient(&mol, &d, params, &h_al, &p_a, &epsmat_a, &mut grad, &mut qshg_a)?;
    let mut qshg_b = vec![0.0f64; mol.nshell * nx];
    orthog_charge_e1a_gradient(&mol, &d, params, &h_al, &p_b, &epsmat_b, &mut grad, &mut qshg_b)?;

    let mut qatg_a = vec![0.0f64; mol.nat * nx];
    let mut qatg_b = vec![0.0f64; mol.nat * nx];
    for (sh_idx, sh) in mol.shells.iter().enumerate() {
        let at = sh.atom;
        for coord in 0..nx {
            qatg_a[cng_idx(nx, at, coord)] += qshg_a[qshg_idx(nx, sh_idx, coord)];
            qatg_b[cng_idx(nx, at, coord)] += qshg_b[qshg_idx(nx, sh_idx, coord)];
        }
    }

    second_third_order_energy_gradient(
        &mol, &d, &gmat, &qsh_a, &qat_a, &qshg_a, &qatg_a, &mut grad,
    );
    second_third_order_energy_gradient(
        &mol, &d, &gmat, &qsh_b, &qat_b, &qshg_b, &qatg_b, &mut grad,
    );
    e1b_gradient(&mol, &d, &cng, &h0, &h_al, &p_tot, &mut grad);
    add_field_gradient_elec(&mol, &smat, &p_tot, m.method.elec_field, &mut grad)?;
    if m.method.elec_field != [0.0, 0.0, 0.0] {
        let atom_core_z = atom_core_charges_from_xtb_mol(&mol);
        for (i, &z) in atom_core_z.iter().enumerate() {
            for k in 0..3 {
                grad[3 * i + k] += -z * m.method.elec_field[k];
            }
        }
    }

    Ok((energy, grad))
}
