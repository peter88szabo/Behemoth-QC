use super::*;

use crate::correlation::mp2::{closed_shell_mp2, Mp2Options};
use crate::hamiltonian::hartree_fock::{
    restricted_hartree_fock, unrestricted_hartree_fock, RhfBasisRepresentation, RhfEriAlgorithm,
    RhfOptions,
};
use crate::molecule::Molecule;

fn water() -> Molecule {
    Molecule::new(
        "3
water
O 0.0 0.0 0.117
H 0.0 0.757 -0.467
H 0.0 -0.757 -0.467
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g")
}

fn hf_options() -> RhfOptions {
    RhfOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
        verbosity: 0,
        ..RhfOptions::default()
    }
}

/// Builds packed AO ERIs in exactly the same representation/algorithm the
/// UHF/RHF drivers above were run with, so they are consistent with the
/// returned molecular-orbital coefficients.
fn matching_packed_eris(
    molecule: &mut Molecule,
    options: &RhfOptions,
) -> crate::molecule_integrals::PackedAoEri {
    let mut prepared = molecule.prepare_hybrid_obara_saika_integrals(
        options.eri_screening_tolerance,
        options.eri_shell_screening,
    );
    match options.basis_representation {
        RhfBasisRepresentation::Spherical => prepared.build_packed_eri_spherical(),
        RhfBasisRepresentation::Cartesian => prepared.build_packed_eri(),
    }
}

/// The primary correctness test (per the implementation notes' own
/// discipline: reproduce an existing, trusted energy from the same class of
/// tensors before trusting a new formula). A closed-shell singlet run
/// through the UHF driver converges to alpha orbitals identical to beta
/// orbitals; in that trivial limit the three-spin-sector UMP2 formula must
/// reduce exactly to the crate's existing, independently validated
/// closed-shell MP2 formula. This is a genuine cross-check between two
/// differently-derived formulas (three-spin-sector UMP2 vs. the RHF
/// same-spin/opposite-spin bookkeeping identity), not a tautology.
#[test]
fn ump2_reduces_to_closed_shell_mp2_for_a_trivial_uhf_reference() {
    let mut rhf_molecule = water();
    let rhf = restricted_hartree_fock(&mut rhf_molecule, &hf_options())
        .unwrap_or_else(|error| panic!("RHF reference must converge: {error}"));
    assert!(rhf.converged);
    let mp2 = closed_shell_mp2(
        &rhf,
        &Mp2Options {
            verbosity: 0,
            ..Mp2Options::default()
        },
    )
    .unwrap_or_else(|error| panic!("closed-shell MP2 must succeed: {error}"));

    let mut uhf_molecule = water();
    let uhf = unrestricted_hartree_fock(&mut uhf_molecule, &hf_options())
        .unwrap_or_else(|error| panic!("UHF reference must converge: {error}"));
    assert!(uhf.converged);
    assert!(
        (uhf.total_energy - rhf.total_energy).abs() < 1.0e-9,
        "UHF must trivially reduce to RHF for a closed-shell singlet: {} vs {}",
        uhf.total_energy,
        rhf.total_energy
    );
    assert_eq!(uhf.alpha_electrons, uhf.beta_electrons);

    let ao_eris = matching_packed_eris(&mut uhf_molecule, &hf_options());
    let ump2 = unrestricted_mp2(
        &uhf,
        &ao_eris,
        &UmpOptions {
            verbosity: 0,
            ..UmpOptions::default()
        },
    )
    .unwrap_or_else(|error| panic!("UMP2 must succeed: {error}"));

    // The same-spin sectors must be equal (alpha orbitals == beta orbitals).
    assert!(
        (ump2.alpha_alpha_correlation_energy - ump2.beta_beta_correlation_energy).abs() < 1.0e-10,
        "alpha-alpha and beta-beta must match exactly when alpha orbitals equal beta orbitals: {} vs {}",
        ump2.alpha_alpha_correlation_energy,
        ump2.beta_beta_correlation_energy
    );

    assert!(
        (ump2.correlation_energy - mp2.correlation_energy).abs() < 1.0e-8,
        "UMP2 must reduce to closed-shell MP2 for a trivial (alpha=beta) UHF reference: \
         UMP2={:.12}, closed-shell MP2={:.12}",
        ump2.correlation_energy,
        mp2.correlation_energy
    );
    assert!(
        (ump2.total_energy - mp2.total_energy).abs() < 1.0e-8,
        "UMP2 total energy must reduce to closed-shell MP2 total energy: {:.12} vs {:.12}",
        ump2.total_energy,
        mp2.total_energy
    );
}

/// A genuine open-shell case: OH radical (doublet), cross-validated against
/// PySCF's independent UHF/UMP2 implementation on the identical geometry and
/// basis (`gto.M(atom='O 0 0 0; H 0 0 0.97', basis='sto-3g', spin=1)`,
/// `mp.UMP2(scf.UHF(mol))`):
///
/// | quantity          | Behemoth        | PySCF           |
/// |-------------------|-----------------|-----------------|
/// | UHF total energy  | -74.3626692144  | -74.3626691948  |
/// | UMP2 correlation  |  -0.0158108406  |  -0.0158108427  |
/// | UMP2 total energy | -74.3784800550  | -74.3784800375  |
///
/// Agreement is at the ~2e-8 Hartree level, consistent with the two codes'
/// differing SCF convergence tolerances rather than an algorithmic
/// discrepancy. This is the external check the closed-shell reduction test
/// above cannot provide by itself, since that test never exercises a case
/// where alpha and beta orbitals actually differ.
#[test]
fn ump2_runs_on_a_genuine_open_shell_doublet() {
    let mut molecule = Molecule::new(
        "2
OH
O 0.0 0.0 0.0
H 0.0 0.0 0.97
",
    )
    .charge(0)
    .multi(2)
    .basis("sto-3g");
    let uhf = unrestricted_hartree_fock(&mut molecule, &hf_options())
        .unwrap_or_else(|error| panic!("UHF reference must converge: {error}"));
    assert!(uhf.converged);
    assert_eq!(uhf.alpha_electrons, uhf.beta_electrons + 1);

    let ao_eris = matching_packed_eris(&mut molecule, &hf_options());
    let ump2 = unrestricted_mp2(
        &uhf,
        &ao_eris,
        &UmpOptions {
            verbosity: 0,
            ..UmpOptions::default()
        },
    )
    .unwrap_or_else(|error| panic!("UMP2 must succeed: {error}"));

    println!(
        "UHF total energy: {:.10}\nUMP2 correlation energy: {:.10}\nUMP2 total energy: {:.10}",
        uhf.total_energy, ump2.correlation_energy, ump2.total_energy
    );
    const PYSCF_UHF_TOTAL_ENERGY: f64 = -74.3626691948;
    const PYSCF_UMP2_TOTAL_ENERGY: f64 = -74.3784800375;
    assert!(
        (uhf.total_energy - PYSCF_UHF_TOTAL_ENERGY).abs() < 1.0e-6,
        "UHF energy disagrees with PySCF: {:.10} vs {:.10}",
        uhf.total_energy,
        PYSCF_UHF_TOTAL_ENERGY
    );
    assert!(
        (ump2.total_energy - PYSCF_UMP2_TOTAL_ENERGY).abs() < 1.0e-6,
        "UMP2 total energy disagrees with PySCF: {:.10} vs {:.10}",
        ump2.total_energy,
        PYSCF_UMP2_TOTAL_ENERGY
    );
    assert!(ump2.alpha_alpha_correlation_energy.is_finite());
    assert!(ump2.beta_beta_correlation_energy.is_finite());
    assert!(ump2.alpha_beta_correlation_energy.is_finite());
    // MP2 correlation is always a second-order energy lowering.
    assert!(
        ump2.correlation_energy < 0.0,
        "UMP2 correlation energy must be negative: {}",
        ump2.correlation_energy
    );
    // Every sector individually lowers the energy too (each term in the sum
    // is a square over a positive denominator with the sign folded in).
    assert!(ump2.alpha_alpha_correlation_energy <= 0.0);
    assert!(ump2.beta_beta_correlation_energy <= 0.0);
    assert!(ump2.alpha_beta_correlation_energy <= 0.0);
}

/// Deterministic storage fixture, with unequal spin spaces and beta orbitals
/// in reverse AO order. These are synthetic data, not a physical SCF result.
/// A permutation lets us check the mixed-spin integral mapping by direct AO
/// indexing. All occupied-virtual gaps are positive and in Hartree.
fn storage_fixture(
    n: usize,
) -> (
    crate::hamiltonian::hartree_fock::UhfResult,
    crate::molecule_integrals::PackedAoEri,
) {
    use crate::hamiltonian::hartree_fock::{HartreeFockTwoElectronMode, UhfResult};
    use crate::molecule_integrals::PackedAoEri;
    use ndarray::Array2;

    let mut packed = PackedAoEri::zeros(n);
    for (index, eri) in packed.values_mut().iter_mut().enumerate() {
        *eri = ((37 * index + 17) % 103) as f64 * 1.0e-5;
    }
    let zero = || Array2::zeros((n, n));
    let reference = UhfResult {
        embedding: None,
        basis_representation: RhfBasisRepresentation::Cartesian,
        two_electron_mode: HartreeFockTwoElectronMode::Exact,
        converged: true,
        total_energy: 0.0,
        electronic_energy: 0.0,
        nuclear_repulsion_energy: 0.0,
        alpha_electrons: n.div_ceil(2),
        beta_electrons: n / 2 - 1,
        alpha_orbital_energies: (0..n).map(|p| p as f64 * 0.1).collect(),
        beta_orbital_energies: (0..n - 1).map(|p| p as f64 * 0.12).collect(),
        alpha_molecular_orbitals: Array2::eye(n),
        beta_molecular_orbitals: Array2::from_shape_fn((n, n - 1), |(i, j)| {
            if i + j == n - 1 {
                1.0
            } else {
                0.0
            }
        }),
        alpha_density: zero(),
        beta_density: zero(),
        density: zero(),
        alpha_fock: zero(),
        beta_fock: zero(),
        core_hamiltonian: zero(),
        overlap: Array2::eye(n),
        spin_squared: 0.0,
        target_spin_squared: 0.0,
        iterations: 0,
        one_electron_integral_seconds: 0.0,
        ao_eri_build_seconds: 0.0,
        scf_seconds: 0.0,
        fock_build_seconds: 0.0,
        wall_time_seconds: 0.0,
        history: vec![],
    };
    (reference, packed)
}

/// At 1 MiB the three outputs cannot coexist with the input arrays, and
/// even one output plus the full half transform exceeds the budget. The
/// same calculation fits with sequential spin contractions and AO tiles.
#[test]
fn ump2_releases_each_sector_and_preserves_frozen_spin_ranges() -> anyhow::Result<()> {
    let (reference, packed) = storage_fixture(27);
    let options = UmpOptions {
        max_memory_mb: 1,
        frozen_alpha_occupied_orbitals: 2,
        frozen_beta_occupied_orbitals: 1,
        verbosity: 0,
        ..UmpOptions::default()
    };
    let (ma, mb) = (12 * 13, 11 * 14);
    let resident = super::driver::resident_bytes(&reference, &packed).unwrap();
    assert_eq!(resident, 8 * (378 * 379 / 2 + 8 * 27 * 27 + 27 * 26 + 53));
    assert!(resident + 8 * (ma * ma + mb * mb + ma * mb) > 1024 * 1024);
    assert!(resident + 8 * (mb * mb + mb * 378) > 1024 * 1024);
    let tiled = unrestricted_mp2(&reference, &packed, &options)?;
    let full = unrestricted_mp2(
        &reference,
        &packed,
        &UmpOptions {
            max_memory_mb: 8,
            ..options
        },
    )?;
    for (left, right) in [
        (
            tiled.alpha_alpha_correlation_energy,
            full.alpha_alpha_correlation_energy,
        ),
        (
            tiled.beta_beta_correlation_energy,
            full.beta_beta_correlation_energy,
        ),
        (
            tiled.alpha_beta_correlation_energy,
            full.alpha_beta_correlation_energy,
        ),
    ] {
        assert!(left < 0.0 && (left - right).abs() < 1.0e-13);
    }
    assert_eq!(tiled.smallest_denominator, full.smallest_denominator);
    // Independent sum over the permuted beta orbitals. Different frozen
    // counts must be applied to their own occupied sets.
    let mut mixed = 0.0;
    for i in 2..14 {
        for a in 14..27 {
            for j in 1..12 {
                for b in 12..26 {
                    let integral = packed.get(i, a, 26 - j, 26 - b);
                    let delta = 0.1 * (i as f64 - a as f64) + 0.12 * (j as f64 - b as f64);
                    mixed += integral * integral / delta;
                }
            }
        }
    }
    assert!((tiled.alpha_beta_correlation_energy - mixed).abs() < 1.0e-13);
    println!(
        "resident {resident} bytes, 3 outputs {} bytes, E_ab {:.12} Eh",
        8 * (ma * ma + mb * mb + ma * mb),
        tiled.alpha_beta_correlation_energy
    );
    Ok(())
}

/// Twelve thousand zero charges change no integral, but their retained
/// site, center, charge and derivative arrays alone occupy 1,056,000 bytes.
/// A 1 MiB target must reject this reference even for a seven-AO system.
#[test]
fn ump2_counts_live_embedding_arrays_before_the_first_transform() -> anyhow::Result<()> {
    use crate::embedding::{LengthUnit, PointCharge, PointChargeEnvironment};
    let mut mol = water();
    let site = PointCharge::new(0.0, [0.0; 3], LengthUnit::Bohr)?;
    mol.method.coulomb_embedding = Some(PointChargeEnvironment::new(vec![site; 12_000]));
    let mut reference = unrestricted_hartree_fock(&mut mol, &hf_options())?;
    let packed = matching_packed_eris(&mut mol, &hf_options());
    let options = UmpOptions {
        max_memory_mb: 1,
        verbosity: 0,
        ..UmpOptions::default()
    };
    let bytes = super::driver::resident_bytes(&reference, &packed).unwrap();
    let err = unrestricted_mp2(&reference, &packed, &options).unwrap_err();
    assert!(
        err.to_string().contains("leaving no transform space"),
        "{err:#}"
    );
    let embedded = unrestricted_mp2(
        &reference,
        &packed,
        &UmpOptions {
            max_memory_mb: 2,
            ..options.clone()
        },
    )?;
    // Removing this exactly zero operator leaves the UHF orbitals valid.
    reference.embedding = None;
    let bare_bytes = super::driver::resident_bytes(&reference, &packed).unwrap();
    assert!(bytes >= bare_bytes + 12_000 * (4 + 3 + 1 + 3) * 8);
    let bare = unrestricted_mp2(&reference, &packed, &options)?;
    assert!((bare.correlation_energy - embedded.correlation_energy).abs() < 1.0e-13);
    Ok(())
}

/// Reject an oversized single block even when it would fit in isolation.
/// If the packed AO data alone exceed the budget, stop before any transform.
#[test]
fn ump2_reserves_inputs_and_rejects_an_unrepresentable_budget() {
    let options = UmpOptions {
        max_memory_mb: 1,
        verbosity: 0,
        ..UmpOptions::default()
    };
    let (reference, packed) = storage_fixture(29);
    let resident = super::driver::resident_bytes(&reference, &packed).unwrap();
    let largest = 8 * (15 * 14) * (15 * 14);
    assert!(resident < 1024 * 1024 && largest < 1024 * 1024 && resident + largest > 1024 * 1024);
    let err = unrestricted_mp2(&reference, &packed, &options).unwrap_err();
    assert!(
        format!("{err:#}").contains("AO-to-MO result requires"),
        "{err:#}"
    );
    let (reference, packed) = storage_fixture(33);
    let err = unrestricted_mp2(&reference, &packed, &options).unwrap_err();
    assert!(
        err.to_string().contains("leaving no transform space"),
        "{err:#}"
    );
    let unlimited = UmpOptions {
        max_memory_mb: usize::MAX,
        ..options
    };
    let err = unrestricted_mp2(&reference, &packed, &unlimited).unwrap_err();
    assert!(err.to_string().contains("too large"), "{err:#}");
}
