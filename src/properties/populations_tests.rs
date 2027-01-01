//! Conservation checks isolate the charge reduction from SCF convergence.
//! The Au fixtures use real def2-SVP ECP metadata, overlap and AO dipole
//! integrals. Their normalized model densities are not ground-state predictions.

use super::*;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::reference::MolecularMetadata;

/// Reproduce the inspection's neutral two-electron Be model and confirm
/// the all-electron fallback and rejection of unusable metadata.
#[test]
fn explicit_electrons_see_only_the_effective_ion() -> Result<()> {
    let mut input = PopulationAnalysisInput {
        overlap: Array2::eye(1),
        p_alpha: Array2::eye(1),
        p_beta: Array2::eye(1),
        ao_to_atom: vec![0],
        atom_labels: vec!["Be".into()],
        atom_z: vec![4.0],
        atom_core_z: Some(vec![2.0]),
        mo_energies: None,
        atom_coords_bohr: vec![[1., 0., 0.]],
        dipole_x: Some(Array2::eye(1)),
        dipole_y: Some(Array2::zeros((1, 1))),
        dipole_z: Some(Array2::zeros((1, 1))),
    };
    let result = population_analysis(&input)?;
    assert_eq!(result.mulliken_charge, vec![0.]);
    assert_eq!(result.lowdin_charge, vec![0.]);
    assert_eq!(result.dipole_exact.unwrap().mu_total, [0.; 3]);
    assert_eq!(result.dipole_xtb.unwrap().mu_total, [0.; 3]);
    input.atom_core_z = None;
    let bare = population_analysis(&input)?;
    assert_eq!(bare.mulliken_charge, vec![2.]);
    assert_eq!(bare.lowdin_charge, vec![2.]);
    for invalid in [vec![], vec![f64::NAN], vec![5.], vec![-1.]] {
        input.atom_core_z = Some(invalid);
        assert!(population_analysis(&input).is_err());
    }
    input.atom_core_z = None;
    input.ao_to_atom[0] = 1;
    assert!(population_analysis(&input).is_err());
    Ok(())
}

/// Use symmetric orthogonalization to occupy 10 alpha and 9 beta
/// functions on the ECP-bearing atom. A spectator H adds a beta electron.
/// Removing one alpha electron instead makes an ion of charge +1.
fn gold_model(with_h: bool, ion: bool, shift_ang: f64) -> Result<PopulationAnalysisResult> {
    let xyz = if with_h {
        format!(
            "2
AuH
Au {shift_ang} 0 0
H {shift_ang} 0 1.5
"
        )
    } else {
        format!(
            "1
Au
Au {shift_ang} 0 0
"
        )
    };
    let mut mol = Molecule::new(&xyz).basis("def2-svp");
    let overlap = mol.build_overlap_matrix();
    let meta = MolecularMetadata::from_ao_molecule(&mol, RhfBasisRepresentation::Cartesian);
    assert_eq!(meta.atom_z[0], 79.);
    assert_eq!(meta.atom_core_z.as_ref().unwrap()[0], 19.);
    let (_, c) = lowdin_s_half_and_inv(&overlap)?;
    let density = |n: usize, hydrogen: bool| {
        let mut occupied = vec![0usize; n + usize::from(hydrogen)];
        for (i, col) in occupied[..n].iter_mut().enumerate() {
            *col = i;
        }
        if hydrogen {
            occupied[n] = meta.ao_to_atom.iter().position(|&a| a == 1).unwrap();
        }
        let co = c.select(ndarray::Axis(1), &occupied);
        co.dot(&co.t())
    };
    let input = PopulationAnalysisInput {
        overlap,
        p_alpha: density(10 - usize::from(ion), false),
        p_beta: density(9, with_h),
        ao_to_atom: meta.ao_to_atom,
        atom_labels: meta.atom_labels,
        atom_z: meta.atom_z,
        atom_core_z: meta.atom_core_z,
        mo_energies: None,
        atom_coords_bohr: meta.atom_coords_bohr,
        dipole_x: None,
        dipole_y: None,
        dipole_z: None,
    }
    .with_dipole_matrices(mol.build_dipole_matrices());
    population_analysis(&input)
}

/// Charge must sum to Q and spin to N_alpha-N_beta for either population
/// convention. Rigid translation through a changes the dipole by Q a
/// (e bohr), hence leaves neutral systems invariant.
#[test]
fn gold_ecp_and_all_electron_spectator_conserve_charge_spin_and_dipole() -> Result<()> {
    for (with_h, ion) in [(false, false), (true, false), (false, true)] {
        let q = if ion { 1.0 } else { 0.0 };
        let spin = if with_h || ion { 0.0 } else { 1.0 };
        let base = gold_model(with_h, ion, 0.)?;
        let moved = gold_model(with_h, ion, 0.5)?;
        for data in [&base, &moved] {
            for charges in [&data.mulliken_charge, &data.lowdin_charge] {
                assert!(
                    (charges.iter().sum::<f64>() - q).abs() < 2e-8,
                    "{charges:?}"
                );
            }
            for spins in [&data.mulliken_spin, &data.lowdin_spin] {
                assert!((spins.iter().sum::<f64>() - spin).abs() < 2e-8, "{spins:?}");
            }
            assert!((data.lowdin_charge[0] - q).abs() < 2e-8);
        }
        for (a, b) in [
            (base.dipole_exact, moved.dipole_exact),
            (base.dipole_xtb, moved.dipole_xtb),
        ] {
            let (a, b) = (a.unwrap().mu_total, b.unwrap().mu_total);
            // The input displacement was specified through the XYZ
            // reader. Test Q times its actual displacement in bohr.
            let delta = [
                q * 0.5 * crate::utils::xyzparser::XYZ_ANGSTROM_TO_BOHR,
                0.,
                0.,
            ];
            for i in 0..3 {
                assert!(
                    (b[i] - a[i] - delta[i]).abs() < 2e-8,
                    "{a:?} -> {b:?}, expected {delta:?}"
                );
            }
        }
    }
    Ok(())
}
