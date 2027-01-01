//! The CASSCF starting-orbital pieces: the orbital file, the MP2 natural
//! orbitals (against PySCF 2.12.1 and ORCA 6.1.1 on N2/cc-pVDZ, spherical,
//! all electrons), and the degenerate-orbital convention.

use anyhow::Result;

use super::degenerate_convention::{fix_degenerate_sets, DEGENERACY_TOLERANCE};
use super::initial_guess::orbitals_from_file;
use crate::correlation::mp2::natural_orbitals::closed_shell_mp2_natural_orbitals;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::molecule::Molecule;
use crate::reference::orbital_file::{read_orbital_file, write_orbital_file, OrbitalFile};

fn n2() -> Result<RhfResult> {
    let mut molecule = Molecule::new("2
N2
N 0.0 0.0 0.0
N 0.0 0.0 1.098
").charge(0).multi(1).basis("cc-pvdz");
    restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )
}

#[test]
fn mp2_natural_orbitals_match_pyscf_and_orca_on_n2() -> Result<()> {
    let rhf = n2()?;
    let natural = closed_shell_mp2_natural_orbitals(&rhf, rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap(), 4000)?;
    // ORCA `%mp2 natorbs true` (NoFrozenCore), orbitals 4-11; PySCF agrees to its 6 printed digits.
    let orca = [1.97174710, 1.96525164, 1.93080264, 1.93080264, 0.06288173, 0.06288173, 0.02371506, 0.01111300];
    for (k, expected) in orca.iter().enumerate() {
        let got = natural.occupations[3 + k];
        assert!((got - expected).abs() < 5.0e-8, "occupation {}: {got:.8} vs ORCA {expected:.8}", 4 + k);
    }
    let electrons: f64 = natural.occupations.sum();
    assert!((electrons - 14.0).abs() < 1.0e-10, "occupations sum to {electrons}");
    // PySCF mp.MP2(mf).e_corr at conv_tol 1e-12; Behemoth's RHF sits ~1e-8 away.
    assert!((natural.correlation_energy - -0.3106866582).abs() < 1.0e-7, "E_corr {}", natural.correlation_energy);
    // Orthonormal in the AO metric.
    let metric = natural.coefficients.t().dot(&rhf.overlap).dot(&natural.coefficients);
    let deviation = metric.indexed_iter().map(|((p, q), v)| (v - if p == q { 1.0 } else { 0.0 }).abs()).fold(0.0, f64::max);
    assert!(deviation < 1.0e-10, "natural orbitals not orthonormal: {deviation:.2e}");
    Ok(())
}

#[test]
fn orbital_file_round_trips_exactly() -> Result<()> {
    let rhf = n2()?;
    let n_mo = rhf.molecular_orbitals.ncols();
    let written = OrbitalFile {
        casscf: None,
        label: "RHF canonical orbitals".to_string(),
        basis_representation: format!("{:?}", rhf.basis_representation),
        nuclear_repulsion: rhf.nuclear_repulsion_energy,
        energies: ndarray::Array1::from(rhf.orbital_energies.clone()),
        occupations: ndarray::Array1::from_shape_fn(n_mo, |p| if p < rhf.occupied_orbitals { 2.0 } else { 0.0 }),
        coefficients: rhf.molecular_orbitals.clone(),
    };
    let path = std::env::temp_dir().join(format!("behemoth_orbital_file_test_{}.orbitals", std::process::id()));
    write_orbital_file(&path, &written)?;
    let read = read_orbital_file(&path)?;
    std::fs::remove_file(&path).ok();
    assert_eq!(read.label, written.label);
    assert_eq!(read.basis_representation, written.basis_representation);
    assert_eq!(read.nuclear_repulsion, written.nuclear_repulsion);
    assert_eq!(read.energies, written.energies);
    assert_eq!(read.occupations, written.occupations);
    assert_eq!(read.coefficients, written.coefficients, "coefficients must round-trip bit for bit");
    let (orbitals, deviation) = orbitals_from_file(&rhf, &read)?;
    assert!(deviation < 1.0e-10);
    assert_eq!(orbitals, rhf.molecular_orbitals);
    Ok(())
}

/// Whatever rotation the eigensolver left inside a degenerate pair, the
/// convention returns the same orbitals -- the property that makes SC-NEVPT2
/// independent of the thread count.
#[test]
fn degenerate_convention_is_independent_of_the_starting_rotation() -> Result<()> {
    let rhf = n2()?;
    let n_mo = rhf.molecular_orbitals.ncols();
    let virtuals: Vec<usize> = (rhf.occupied_orbitals..n_mo).collect();
    let energies: Vec<f64> = virtuals.iter().map(|&p| rhf.orbital_energies[p]).collect();
    let mut direct = rhf.molecular_orbitals.clone();
    let rotated_count = fix_degenerate_sets(&mut direct, &rhf.overlap, &virtuals, &energies, DEGENERACY_TOLERANCE)?;
    assert!(rotated_count >= 4, "N2/cc-pVDZ has degenerate pi virtuals; found {rotated_count}");
    for angle in [0.3_f64, 1.1, 2.5] {
        let mut scrambled = rhf.molecular_orbitals.clone();
        for a in 0..virtuals.len() - 1 {
            if (energies[a + 1] - energies[a]).abs() < DEGENERACY_TOLERANCE {
                let (p, q) = (virtuals[a], virtuals[a + 1]);
                let (x, y) = (scrambled.column(p).to_owned(), scrambled.column(q).to_owned());
                scrambled.column_mut(p).assign(&(&x * angle.cos() + &y * angle.sin()));
                scrambled.column_mut(q).assign(&(&y * angle.cos() - &x * angle.sin()));
            }
        }
        fix_degenerate_sets(&mut scrambled, &rhf.overlap, &virtuals, &energies, DEGENERACY_TOLERANCE)?;
        let difference = (&scrambled - &direct).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        println!("  pre-rotation {angle}: max |C - C_direct| = {difference:.2e}");
        assert!(difference < 1.0e-9, "convention depends on the starting rotation: {difference:.2e}");
    }
    Ok(())
}
