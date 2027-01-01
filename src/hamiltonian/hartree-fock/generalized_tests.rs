use super::*;
use crate::molecule::Molecule;
#[test]
fn closed_shell_generalized_matches_rhf() {
    let m = Molecule::new(
        "\
H 0 0 0
H 0 0 0.74",
    )
    .basis("sto-3g");
    let o = RhfOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        verbosity: 0,
        ..Default::default()
    };
    let scalar = restricted_hartree_fock(&mut m.clone(), &o).unwrap();
    let result = generalized_hartree_fock(&mut m.clone(), &o).unwrap();
    assert!((scalar.total_energy - result.total_energy).abs() < 2e-10);
    let ps = result.density.dot(&result.overlap);
    let electrons: (f64, f64) = (
        ps.diag().iter().map(|z| z.re).sum(),
        ps.diag().iter().map(|z| z.im).sum(),
    );
    assert!((electrons.0 - 2.0).abs() < 1e-10 && electrons.1.abs() < 1e-12);
    let residual = ps.dot(&result.density) - &result.density;
    assert!(residual.iter().all(|z| z.norm() < 1e-10));
}

#[test]
fn generalized_one_electron_cancels_self_interaction() {
    let mut m = Molecule::new("H 0 0 0").multi(2).basis("sto-3g");
    let opts = RhfOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        verbosity: 0,
        ..Default::default()
    };
    let result = generalized_hartree_fock(&mut m, &opts).unwrap();
    let h = m.build_kinetic_matrix() + m.build_nuclear_attraction_matrix();
    let s = m.build_overlap_matrix();
    assert!((h[[0, 0]] / s[[0, 0]] - result.total_energy).abs() < 1e-10);
}
