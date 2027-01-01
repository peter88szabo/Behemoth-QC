//! ROHF (restricted open-shell) GFN1-xTB SCF solvers.

use anyhow::{bail, Result};

use crate::molecule::{DiisError, InitialGuess, Molecule, ScfMixer};
use crate::numeric::linalg::{
    array2_to_vec2, flatten_array2_row_major, symmetrize_in_place_array2, unflatten_square_array2,
    Backend, LinAlg,
};
use crate::properties::PopulationAnalysisInput;
use crate::solver::broyden::Broyden;
use crate::solver::diis::Diis;
use crate::solver::fermi::fermi_occupations;

use super::core::{
    atom_core_charges_from_xtb_mol, atom_multipole_matrices_array2,
    build_xtb_mol_from_molecule_unrestricted, damp_charges, dipole_matrices_array2, dot_mat_array2,
    fock_matrix_array2, gamma_matrix_array2, grimme_shell_charge_guess, overlap_matrix_array2,
    rmsdq, update_dists, update_shell_atom_charges_array2, Distances,
};
use super::gfn1::*;
use super::scf_common::{
    apply_level_shift_array2, print_scf_cycle, print_scf_header, restricted_energy_components,
    scf_convergence, ScfAccelerator, XtbGeneralizedEigenSolver,
};
use super::{XtbEnergy, XtbParams};

/// ROHF GFN1-xTB energy + analytic gradient (Hartree, Hartree/bohr).
///
/// Note:
/// - Uses explicit-derivative + Pulay terms with ROHF occupations.
/// - For SCF-type energies (HF/KS-DFT/self-consistent TB/xTB), stationarity
///   w.r.t. orbital rotations removes explicit CPHF/Z-vector response terms.
///   What remains: explicit derivatives of the Hamiltonian/interaction terms
///   (including charge-dependent pieces, gamma_AB, damping, etc.) plus the
///   Pulay term via the energy-weighted density W.
pub fn gfn1_energy_gradient_rohf(
    m: &Molecule,
    params: &XtbParams,
    verbosity: u8,
) -> Result<(XtbEnergy, Vec<f64>)> {
    gfn1_energy_gradient_rohf_with_restart(m, params, verbosity, None)
}

pub fn gfn1_energy_gradient_rohf_with_restart(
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

    let (mut mo_energies, mut cmat_a) = {
        let (e, c) = eigensolver.solve(&h0_a, 1)?;
        (e.to_vec(), c)
    };
    let mut occ_tot = if m.method.elec_temp > 0.0 {
        let occ_a = fermi_occupations(&mo_energies, na as f64, m.method.elec_temp)?;
        let occ_b = fermi_occupations(&mo_energies, nb as f64, m.method.elec_temp)?;
        occ_a
            .iter()
            .zip(occ_b.iter())
            .map(|(a, b)| a + b)
            .collect::<Vec<_>>()
    } else {
        let mut occ = vec![0.0f64; mol.nbf];
        for i in 0..nb {
            occ[i] = 2.0;
        }
        for i in nb..na {
            occ[i] = 1.0;
        }
        occ
    };
    let mut pmat_a = super::core::density_matrix_from_c_with_occ_array2(&cmat_a, &occ_tot);

    let mut qsh = vec![0.0f64; mol.nshell];
    let mut oqsh = vec![0.0f64; mol.nshell];
    let mut qat = vec![0.0f64; mol.nat];
    let mut oqat = vec![0.0f64; mol.nat];
    if let Some(restart) = restart {
        restart.assign_total_charges(&mol, &mut qsh, &mut qat)?;
    } else if m.method.initial_guess == InitialGuess::Grimme {
        let (qsh_guess, qat_guess) = grimme_shell_charge_guess(&mol, m.charge as f64);
        qsh = qsh_guess;
        qat = qat_guess;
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
    let mut accelerator = ScfAccelerator::new(&m.method, mol.nshell)?;
    print_scf_header(verbosity);

    let mut converged = false;
    let mut scf_iterations = 0usize;
    for iter in 1..=maxscfcycles {
        update_shell_atom_charges_array2(
            &mol, &pmat_a, &smat_a, &mut qsh, &mut qat, &mut oqsh, &mut oqat,
        );
        ehamilold = ehamil;

        let scf_e = restricted_energy_components(&mol, &pmat_a, &h0_a, &gmat_a, &qsh, &qat);
        e1 = scf_e.e1;
        e2 = scf_e.e2;
        e3 = scf_e.e3;
        ehamil = scf_e.e_elec;
        print_scf_cycle(verbosity, iter, scf_e, ehamilold);
        let convergence = scf_convergence(ehamil, ehamilold, &qsh, &oqsh, ethresh, qconv);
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

        let fmat_a = accelerator.mix_charges_and_fock(
            iter, &linalg, &mol, &smat_a, &h0_a, &gmat_a, &pmat_a, &mut qsh, &mut qat, &oqsh, &oqat,
        )?;
        let fmat_diag =
            apply_level_shift_array2(&fmat_a, &smat_a, &cmat_a, na, m.method.level_shift);
        let (e, c) = eigensolver.solve(&fmat_diag, 1)?;
        mo_energies = e.to_vec();
        cmat_a = c;
        occ_tot = if m.method.elec_temp > 0.0 {
            let occ_a = fermi_occupations(&mo_energies, na as f64, m.method.elec_temp)?;
            let occ_b = fermi_occupations(&mo_energies, nb as f64, m.method.elec_temp)?;
            occ_a
                .iter()
                .zip(occ_b.iter())
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>()
        } else {
            let mut occ = vec![0.0f64; mol.nbf];
            for i in 0..nb {
                occ[i] = 2.0;
            }
            for i in nb..na {
                occ[i] = 1.0;
            }
            occ
        };
        pmat_a = super::core::density_matrix_from_c_with_occ_array2(&cmat_a, &occ_tot);
    }

    if !converged {
        bail!("SCF did not converge in {maxscfcycles} cycles");
    }

    let (occ_a, occ_b) = if m.method.elec_temp > 0.0 {
        let occ_a = fermi_occupations(&mo_energies, na as f64, m.method.elec_temp)?;
        let occ_b = fermi_occupations(&mo_energies, nb as f64, m.method.elec_temp)?;
        (occ_a, occ_b)
    } else {
        let mut occ_a = vec![0.0f64; mol.nbf];
        let mut occ_b = vec![0.0f64; mol.nbf];
        for i in 0..na {
            occ_a[i] = 1.0;
        }
        for i in 0..nb {
            occ_b[i] = 1.0;
        }
        (occ_a, occ_b)
    };
    let p_alpha_a = super::core::density_matrix_from_c_with_occ_array2(&cmat_a, &occ_a);
    let p_beta_a = super::core::density_matrix_from_c_with_occ_array2(&cmat_a, &occ_b);
    let ao_to_atom = ao_to_atom_from_xtb_mol(&mol);
    let atom_labels = m.atom.iter().map(|a| a.element.clone()).collect::<Vec<_>>();
    let atom_core_z = atom_core_charges_from_xtb_mol(&mol);
    let e_total = ehamil + e_rep + e_disp + nuclear_field_energy(&mol, m.method.elec_field);
    let thermal =
        electronic_thermal_correction(m.method.elec_temp, &occ_a, &occ_b, ehamil, e_total);
    let scf_data = Some(PopulationAnalysisInput {
        overlap: smat_a.clone(),
        p_alpha: p_alpha_a,
        p_beta: p_beta_a,
        ao_to_atom: ao_to_atom.clone(),
        atom_labels: atom_labels.clone(),
        atom_z: m.atom.iter().map(|a| a.nproton as f64).collect(),
        atom_core_z: Some(atom_core_z.clone()),
        mo_energies: Some(mo_energies.clone()),
        atom_coords_bohr: mol.x_bohr.clone(),
        dipole_x: dipoles.as_ref().map(|matrices| matrices[0].clone()),
        dipole_y: dipoles.as_ref().map(|matrices| matrices[1].clone()),
        dipole_z: dipoles.as_ref().map(|matrices| matrices[2].clone()),
    });
    let final_fock_a = fock_matrix_array2(&mol, &smat_a, &h0_a, &gmat_a, &qsh, &qat);
    let gamma_atom = atom_gamma_from_xtb_mol(&mol, &gmat_a);
    let wavefunction = Some(XtbWavefunction {
        overlap: smat_a.clone(),
        ao_to_atom,
        atom_labels,
        atom_coords_bohr: mol.x_bohr.clone(),
        ao_kinds: ao_angular_kinds_from_xtb_mol(&mol),
        h0: h0_a.clone(),
        fock_alpha: final_fock_a.clone(),
        fock_beta: final_fock_a,
        gamma_atom,
        atom_multipoles: m
            .method
            .xtb_atom_multipoles
            .then(|| atom_multipole_matrices_array2(&mol, 2)),
        c_alpha: cmat_a.clone(),
        c_beta: cmat_a.clone(),
        occ_alpha: occ_a.clone(),
        occ_beta: occ_b.clone(),
        mo_energies_alpha: mo_energies.clone(),
        mo_energies_beta: mo_energies.clone(),
    });

    // Convert SCF matrices back to Vec<Vec<f64>> for the downstream gradient routines.
    let smat = array2_to_vec2(&smat_a);
    let h0 = array2_to_vec2(&h0_a);
    let gmat = array2_to_vec2(&gmat_a);
    let pmat = array2_to_vec2(&pmat_a);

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
        charges_atom: qat.clone(),
        charges_shell: qsh.clone(),
        spin_charges: None,
        mo_energies: mo_energies.clone(),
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

    let mut grad = vec![0.0f64; nx];
    repulsion_grad(&mol, &d, params, &mut grad);
    let cng = coordination_numbers_grad(&mol, &d, params);
    dispersion_energy_grad(&mol, &d, params, &cns, &cng, &mut grad);

    let epsmat = array2_to_vec2(&epsmat_from_c_array2_with_occ(
        &cmat_a,
        &mo_energies,
        &occ_tot,
    ));
    let mut qshg = vec![0.0f64; mol.nshell * nx];
    orthog_charge_e1a_gradient(&mol, &d, params, &h_al, &pmat, &epsmat, &mut grad, &mut qshg)?;

    let mut qatg = vec![0.0f64; mol.nat * nx];
    for (sh_idx, sh) in mol.shells.iter().enumerate() {
        let at = sh.atom;
        for coord in 0..nx {
            qatg[cng_idx(nx, at, coord)] += qshg[qshg_idx(nx, sh_idx, coord)];
        }
    }

    second_third_order_energy_gradient(&mol, &d, &gmat, &qsh, &qat, &qshg, &qatg, &mut grad);
    e1b_gradient(&mol, &d, &cng, &h0, &h_al, &pmat, &mut grad);
    add_field_gradient_elec(&mol, &smat, &pmat, m.method.elec_field, &mut grad)?;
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
