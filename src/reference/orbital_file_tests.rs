//! The orbital file must round-trip bit for bit, CASSCF section included:
//! a later `initguess = read_from_file` run starts from exactly these numbers.

use ndarray::{Array1, Array2};

use super::orbital_file::{read_orbital_file, write_orbital_file, CasscfWavefunction, CiBlock, OrbitalFile};

fn orbitals(casscf: Option<CasscfWavefunction>) -> OrbitalFile {
    let (n_ao, n_mo) = (6, 5);
    OrbitalFile {
        label: "CASSCF wavefunction (test)".to_string(),
        basis_representation: "Spherical".to_string(),
        nuclear_repulsion: 9.0 / 7.0,
        energies: Array1::from_iter((0..n_mo).map(|p| -1.0 / (p as f64 + 3.0))),
        occupations: Array1::from(vec![2.0, 1.0 + 1.0 / 3.0, 0.0, 2.0 / 3.0, 0.0]),
        coefficients: Array2::from_shape_fn((n_ao, n_mo), |(mu, p)| ((mu * n_mo + p) as f64).sin() / 7.0),
        casscf,
    }
}

/// A singlet and a triplet block over active MOs 3 and 5 (non-contiguous, so
/// a reader that assumes a frontier window fails).
fn wavefunction() -> CasscfWavefunction {
    let singlet = CiBlock {
        multiplicity: 1,
        n_alpha: 1,
        n_beta: 1,
        energies: vec![-1.0 - 1.0 / 3.0, -0.1 / 3.0],
        spin_squared: vec![1.0e-15, 2.0 + 1.0e-13],
        weights: vec![0.5, 0.5],
        determinants: vec![(0b01, 0b01), (0b01, 0b10), (0b10, 0b01), (0b10, 0b10)],
        vectors: Array2::from_shape_fn((4, 2), |(d, r)| ((d + 4 * r) as f64 + 0.5).cos() / 3.0),
    };
    let triplet = CiBlock {
        multiplicity: 3,
        n_alpha: 2,
        n_beta: 0,
        energies: vec![-1.25 / 3.0],
        spin_squared: vec![2.0],
        weights: vec![0.0],
        determinants: vec![(0b11, 0)],
        vectors: Array2::from_elem((1, 1), -1.0),
    };
    CasscfWavefunction { inactive: vec![0, 1], active: vec![2, 4], blocks: vec![singlet, triplet] }
}

fn temporary(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("behemoth_{}_{name}", std::process::id()))
}

#[test]
fn casscf_wavefunction_round_trips_exactly() {
    let written = orbitals(Some(wavefunction()));
    let path = temporary("casscf.orbitals");
    write_orbital_file(&path, &written).unwrap();
    let read = read_orbital_file(&path).unwrap();
    std::fs::remove_file(&path).ok();

    assert_eq!(read.coefficients, written.coefficients);
    assert_eq!(read.energies, written.energies);
    assert_eq!(read.occupations, written.occupations);
    let (expected, got) = (written.casscf.unwrap(), read.casscf.expect("the CASSCF section is read back"));
    assert_eq!(got.inactive, expected.inactive);
    assert_eq!(got.active, expected.active);
    assert_eq!(got.blocks.len(), 2);
    for (a, b) in got.blocks.iter().zip(&expected.blocks) {
        assert_eq!((a.multiplicity, a.n_alpha, a.n_beta), (b.multiplicity, b.n_alpha, b.n_beta));
        assert_eq!(a.energies, b.energies);
        assert_eq!(a.spin_squared, b.spin_squared);
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.determinants, b.determinants);
        assert_eq!(a.vectors, b.vectors);
    }
}

#[test]
fn file_without_casscf_section_still_reads() {
    let written = orbitals(None);
    let path = temporary("plain.orbitals");
    write_orbital_file(&path, &written).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let read = read_orbital_file(&path).unwrap();
    std::fs::remove_file(&path).ok();
    assert!(!text.contains("casscf"), "a plain orbital file has no CASSCF section");
    assert!(read.casscf.is_none());
    assert_eq!(read.coefficients, written.coefficients);
}
