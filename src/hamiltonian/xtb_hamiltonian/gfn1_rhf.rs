//! RHF (closed-shell) GFN1-xTB SCF solvers.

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
    atom_core_charges_from_xtb_mol, atom_multipole_matrices_array2, build_xtb_mol_from_molecule,
    damp_charges, density_matrix_from_c_array2, density_matrix_from_c_with_occ_array2,
    dipole_matrices_array2, dot_mat_array2, fock_matrix_array2, gamma_matrix_array2,
    grimme_shell_charge_guess, overlap_matrix_array2, rmsdq, update_dists,
    update_shell_atom_charges_array2, Distances,
};
use super::embedding_point_charge::{
    apply_xtb_damped_hamiltonian, prepare_xtb_damped_embedding, xtb_damped_core_energy,
    xtb_damped_embedding_energy, xtb_damped_point_charge_gradient, xtb_damped_qm_gradient,
};
use super::gfn1::*;
use super::scf_common::{
    apply_level_shift_array2, print_scf_cycle, print_scf_header, restricted_energy_components,
    scf_convergence, ScfAccelerator, XtbGeneralizedEigenSolver,
};
use super::{XtbEnergy, XtbParams};

/// Returns energies in Hartree (atomic units).
///
/// SCF outline:
/// 1) Precompute `Erep`, `CN`, `Edisp`.
/// 2) Build `S`, `H0`, and `G`.
/// 3) Initial guess: diagonalize `H0` in Löwdin-orthogonalized basis, build `P`.
/// 4) Iterate:
///    - update shell/atomic charges from `P` and `S`
///    - compute `E0th=Tr[P H0]`, `E2nd=1/2 q^T G q`, `E3rd=1/3 Σ q_A^3 Γ_A`
///    - check `|ΔEelec|` for convergence
///    - damp charges and rebuild `F`, diagonalize, update `P`
pub fn gfn1_energy_closed_shell(
    m: &Molecule,
    params: &XtbParams,
    verbosity: u8,
) -> Result<XtbEnergy> {
    gfn1_energy_closed_shell_with_restart(m, params, verbosity, None)
}

pub fn gfn1_energy_closed_shell_with_restart(
    m: &Molecule,
    params: &XtbParams,
    verbosity: u8,
    restart: Option<&XtbScfRestart>,
) -> Result<XtbEnergy> {
    let mol = build_xtb_mol_from_molecule(m, params)?;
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

    let smat = overlap_matrix_array2(&mol);
    let dipoles = (m.method.xtb_dipole_matrices || m.method.elec_field != [0.0; 3])
        .then(|| dipole_matrices_array2(&mol, &[0.0, 0.0, 0.0]));
    let (h0_base, _h_al) = zeroth_order_hamiltonian_array2_with_dipoles(
        &mol,
        &d,
        params,
        &cns,
        &smat,
        m.method.elec_field,
        dipoles.as_ref(),
    );
    let embedding =
        prepare_xtb_damped_embedding(&mol, params, m.method.point_charge_embedding.as_ref())?;
    let mut h0 = h0_base.clone();
    apply_xtb_damped_hamiltonian(&mut h0, &mol, &smat, embedding.as_ref());
    let embedding_core = xtb_damped_core_energy(&mol, embedding.as_ref());
    let gmat = gamma_matrix_array2(&mol, &d);

    // Factorize the fixed overlap once and reuse the generalized eigensolver workspace.
    let mut eigensolver = XtbGeneralizedEigenSolver::new(&smat, 1e-10)?;

    // Initial guess from H0: diagonalize H0 in the orthonormalized basis (reuse X).
    let (mut mo_energies, mut cmat) = {
        let (e, c) = eigensolver.solve(&h0, 1)?;
        (e.to_vec(), c)
    };
    let mut pmat = if m.method.elec_temp > 0.0 {
        let occ = fermi_occupations(&mo_energies, mol.nelec as f64 / 2.0, m.method.elec_temp)?;
        let occ2 = occ.iter().map(|&x| 2.0 * x).collect::<Vec<_>>();
        density_matrix_from_c_with_occ_array2(&cmat, &occ2)
    } else {
        density_matrix_from_c_array2(&cmat, mol.nocc)
    };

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

    let mut ehamil: f64 = 0.0;
    let mut ehamilold: f64 = 0.0;
    let ethresh = m.method.scf_energy_threshold;
    let qconv = m.method.scf_charge_threshold;
    let mut final_energy_change = f64::INFINITY;
    let mut final_charge_rms = f64::INFINITY;
    let maxscfcycles = m.method.max_scf_cycles;
    let mut accelerator = ScfAccelerator::new(&m.method, mol.nshell)?;
    print_scf_header(verbosity);
    for iter in 1..=maxscfcycles {
        update_shell_atom_charges_array2(
            &mol, &pmat, &smat, &mut qsh, &mut qat, &mut oqsh, &mut oqat,
        );
        ehamilold = ehamil;

        let scf_e = restricted_energy_components(&mol, &pmat, &h0, &gmat, &qsh, &qat);
        ehamil = scf_e.e_elec;
        print_scf_cycle(verbosity, iter, scf_e, ehamilold);
        let convergence = scf_convergence(ehamil, ehamilold, &qsh, &oqsh, ethresh, qconv);
        final_energy_change = convergence.delta_energy;
        final_charge_rms = convergence.charge_rms;
        if convergence.converged {
            if verbosity > 0 {
                println!("Convergence reached");
            }
            let e_total = ehamil
                + e_rep
                + e_disp
                + nuclear_field_energy(&mol, m.method.elec_field)
                + embedding_core;
            let embedding_energy = xtb_damped_embedding_energy(&qsh, embedding.as_ref());
            let ao_to_atom = ao_to_atom_from_xtb_mol(&mol);
            let atom_labels = m.atom.iter().map(|a| a.element.clone()).collect::<Vec<_>>();
            let atom_core_z = atom_core_charges_from_xtb_mol(&mol);
            let occ_spin = if m.method.elec_temp > 0.0 {
                fermi_occupations(&mo_energies, mol.nelec as f64 / 2.0, m.method.elec_temp)?
            } else {
                let mut occ = vec![0.0f64; mol.nbf];
                for i in 0..mol.nocc {
                    occ[i] = 1.0;
                }
                occ
            };
            let thermal = electronic_thermal_correction(
                m.method.elec_temp,
                &occ_spin,
                &occ_spin,
                ehamil,
                e_total,
            );
            let scf_data = Some(PopulationAnalysisInput {
                overlap: smat.clone(),
                p_alpha: &pmat * 0.5,
                p_beta: &pmat * 0.5,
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
            let final_fock = fock_matrix_array2(&mol, &smat, &h0, &gmat, &qsh, &qat);
            let gamma_atom = atom_gamma_from_xtb_mol(&mol, &gmat);
            let wavefunction = Some(XtbWavefunction {
                overlap: smat.clone(),
                ao_to_atom,
                atom_labels,
                atom_coords_bohr: mol.x_bohr.clone(),
                ao_kinds: ao_angular_kinds_from_xtb_mol(&mol),
                h0: h0.clone(),
                fock_alpha: final_fock.clone(),
                fock_beta: final_fock,
                gamma_atom,
                atom_multipoles: m
                    .method
                    .xtb_atom_multipoles
                    .then(|| atom_multipole_matrices_array2(&mol, 2)),
                c_alpha: cmat.clone(),
                c_beta: cmat.clone(),
                occ_alpha: occ_spin.clone(),
                occ_beta: occ_spin.clone(),
                mo_energies_alpha: mo_energies.clone(),
                mo_energies_beta: mo_energies.clone(),
            });
            return Ok(XtbEnergy {
                e_total,
                e_elec: ehamil,
                e1: scf_e.e1,
                e2: scf_e.e2,
                e3: scf_e.e3,
                e_rep,
                e_disp,
                embedding_energy,
                point_charge_gradient: None,
                thermal,
                charges_atom: qat,
                charges_shell: qsh,
                spin_charges: None,
                mo_energies,
                scf_iterations: iter,
                scf_report: scf_report_from_method(
                    &m.method,
                    restart,
                    iter,
                    final_energy_change,
                    final_charge_rms,
                ),
                scf_data,
                wavefunction,
            });
        }

        let fmat = accelerator.mix_charges_and_fock(
            iter, &linalg, &mol, &smat, &h0, &gmat, &pmat, &mut qsh, &mut qat, &oqsh, &oqat,
        )?;
        let fmat_diag =
            apply_level_shift_array2(&fmat, &smat, &cmat, mol.nocc, m.method.level_shift);
        let (e, c) = eigensolver.solve(&fmat_diag, 1)?;
        mo_energies = e.to_vec();
        cmat = c;
        pmat = if m.method.elec_temp > 0.0 {
            let occ = fermi_occupations(&mo_energies, mol.nelec as f64 / 2.0, m.method.elec_temp)?;
            let occ2 = occ.iter().map(|&x| 2.0 * x).collect::<Vec<_>>();
            density_matrix_from_c_with_occ_array2(&cmat, &occ2)
        } else {
            density_matrix_from_c_array2(&cmat, mol.nocc)
        };
    }

    bail!("SCF did not converge in {maxscfcycles} cycles")
}

/// Closed-shell GFN1-xTB energy + analytic gradient (Hartree, Hartree/bohr).
///
/// RHF gradient mapping (AO form):
/// - `Tr[P h_R]`: overlap-scaled H0 term in `orthog_charge_e1a_gradient` plus
///   CN/geometry prefactors in `e1b_gradient`.
/// - `-Tr[W S_R]`: Pulay term from energy-weighted density `epsmat` in
///   `orthog_charge_e1a_gradient`.
/// - `1/2 Tr[P G_R]`: gamma/charge-response terms in
///   `second_third_order_energy_gradient`.
/// - `dE_nuc/dR + dE_extra/dR`: `repulsion_grad` and `dispersion_energy_grad`.
pub fn gfn1_energy_gradient_closed_shell(
    m: &Molecule,
    params: &XtbParams,
    verbosity: u8,
) -> Result<(XtbEnergy, Vec<f64>)> {
    gfn1_energy_gradient_closed_shell_with_restart(m, params, verbosity, None)
}

pub fn gfn1_energy_gradient_closed_shell_with_restart(
    m: &Molecule,
    params: &XtbParams,
    verbosity: u8,
    restart: Option<&XtbScfRestart>,
) -> Result<(XtbEnergy, Vec<f64>)> {
    let mol = build_xtb_mol_from_molecule(m, params)?;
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
    let embedding =
        prepare_xtb_damped_embedding(&mol, params, m.method.point_charge_embedding.as_ref())?;
    let mut h0_embedded_a = h0_a.clone();
    apply_xtb_damped_hamiltonian(&mut h0_embedded_a, &mol, &smat_a, embedding.as_ref());
    let embedding_core = xtb_damped_core_energy(&mol, embedding.as_ref());
    let gmat_a = gamma_matrix_array2(&mol, &d);

    // Factorize the fixed overlap once and reuse the generalized eigensolver workspace.
    let mut eigensolver = XtbGeneralizedEigenSolver::new(&smat_a, 1e-10)?;

    let (mut mo_energies, mut cmat_a) = {
        let (e, c) = eigensolver.solve(&h0_embedded_a, 1)?;
        (e.to_vec(), c)
    };
    let mut pmat_a = if m.method.elec_temp > 0.0 {
        let occ = fermi_occupations(&mo_energies, mol.nelec as f64 / 2.0, m.method.elec_temp)?;
        let occ2 = occ.iter().map(|&x| 2.0 * x).collect::<Vec<_>>();
        density_matrix_from_c_with_occ_array2(&cmat_a, &occ2)
    } else {
        density_matrix_from_c_array2(&cmat_a, mol.nocc)
    };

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

    let mut ehamil: f64 = 0.0;
    let mut ehamilold: f64 = 0.0;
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

        let scf_e =
            restricted_energy_components(&mol, &pmat_a, &h0_embedded_a, &gmat_a, &qsh, &qat);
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
            iter,
            &linalg,
            &mol,
            &smat_a,
            &h0_embedded_a,
            &gmat_a,
            &pmat_a,
            &mut qsh,
            &mut qat,
            &oqsh,
            &oqat,
        )?;
        let fmat_diag =
            apply_level_shift_array2(&fmat_a, &smat_a, &cmat_a, mol.nocc, m.method.level_shift);
        let (e, c) = eigensolver.solve(&fmat_diag, 1)?;
        mo_energies = e.to_vec();
        cmat_a = c;
        pmat_a = if m.method.elec_temp > 0.0 {
            let occ = fermi_occupations(&mo_energies, mol.nelec as f64 / 2.0, m.method.elec_temp)?;
            let occ2 = occ.iter().map(|&x| 2.0 * x).collect::<Vec<_>>();
            density_matrix_from_c_with_occ_array2(&cmat_a, &occ2)
        } else {
            density_matrix_from_c_array2(&cmat_a, mol.nocc)
        };
    }

    if !converged {
        bail!("SCF did not converge in {maxscfcycles} cycles");
    }

    let ao_to_atom = ao_to_atom_from_xtb_mol(&mol);
    let atom_labels = m.atom.iter().map(|a| a.element.clone()).collect::<Vec<_>>();
    let atom_core_z = atom_core_charges_from_xtb_mol(&mol);
    let occ_spin = if m.method.elec_temp > 0.0 {
        fermi_occupations(&mo_energies, mol.nelec as f64 / 2.0, m.method.elec_temp)?
    } else {
        let mut occ = vec![0.0f64; mol.nbf];
        for i in 0..mol.nocc {
            occ[i] = 1.0;
        }
        occ
    };
    let e_total =
        ehamil + e_rep + e_disp + nuclear_field_energy(&mol, m.method.elec_field) + embedding_core;
    let thermal =
        electronic_thermal_correction(m.method.elec_temp, &occ_spin, &occ_spin, ehamil, e_total);
    let scf_data = Some(PopulationAnalysisInput {
        overlap: smat_a.clone(),
        p_alpha: &pmat_a * 0.5,
        p_beta: &pmat_a * 0.5,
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
    let final_fock_a = fock_matrix_array2(&mol, &smat_a, &h0_embedded_a, &gmat_a, &qsh, &qat);
    let gamma_atom = atom_gamma_from_xtb_mol(&mol, &gmat_a);
    let wavefunction = Some(XtbWavefunction {
        overlap: smat_a.clone(),
        ao_to_atom,
        atom_labels,
        atom_coords_bohr: mol.x_bohr.clone(),
        ao_kinds: ao_angular_kinds_from_xtb_mol(&mol),
        h0: h0_embedded_a.clone(),
        fock_alpha: final_fock_a.clone(),
        fock_beta: final_fock_a,
        gamma_atom,
        atom_multipoles: m
            .method
            .xtb_atom_multipoles
            .then(|| atom_multipole_matrices_array2(&mol, 2)),
        c_alpha: cmat_a.clone(),
        c_beta: cmat_a.clone(),
        occ_alpha: occ_spin.clone(),
        occ_beta: occ_spin.clone(),
        mo_energies_alpha: mo_energies.clone(),
        mo_energies_beta: mo_energies.clone(),
    });

    // Convert SCF matrices back to Vec<Vec<f64>> for the downstream gradient routines.
    let smat = array2_to_vec2(&smat_a);
    let h0 = array2_to_vec2(&h0_a);
    let gmat = array2_to_vec2(&gmat_a);
    let pmat = array2_to_vec2(&pmat_a);
    let embedding_energy = xtb_damped_embedding_energy(&qsh, embedding.as_ref());
    let point_charge_gradient = embedding
        .as_ref()
        .map(|_| xtb_damped_point_charge_gradient(&mol, &qsh, embedding.as_ref()));

    let energy = XtbEnergy {
        e_total,
        e_elec: ehamil,
        e1,
        e2,
        e3,
        e_rep,
        e_disp,
        embedding_energy,
        point_charge_gradient,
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

    let epsmat_a = if m.method.elec_temp > 0.0 {
        let occ_total = occ_spin.iter().map(|&x| 2.0 * x).collect::<Vec<_>>();
        epsmat_from_c_array2_with_occ(&cmat_a, &mo_energies, &occ_total)
    } else {
        epsmat_from_c_array2(&cmat_a, &mo_energies, mol.nocc)
    };
    let epsmat = array2_to_vec2(&epsmat_a);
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
    xtb_damped_qm_gradient(&mol, &smat, &pmat, &qsh, &mut grad, embedding.as_ref())?;

    Ok((energy, grad))
}
