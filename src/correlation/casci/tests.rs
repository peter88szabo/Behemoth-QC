use super::*;
use crate::correlation::dft::RksOptions;
use crate::correlation::rijk::RiJkOptions;
use crate::hamiltonian::hartree_fock::{
    build_packed_eris_for_reference, restricted_hartree_fock, restricted_open_shell_hartree_fock,
    HartreeFockTwoElectronMode, RhfOptions,
};
use crate::molecule::Molecule;

#[test]
fn h2_sto3g_cas_2_2_matches_pyscf_fci() {
    let mut molecule = Molecule::new(
        "2
H2 at 1.4 bohr
H 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.740848
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    let rhf = restricted_hartree_fock(&mut molecule, &quiet_rhf_options()).unwrap();
    let active_space = AbInitioCasciActiveSpace::new(vec![0, 1]);
    let options = AbInitioCasciOptions {
        solver: CasciOptions {
            solver: SolverMode::Dense,
            build_dense_hamiltonian: true,
            ..CasciOptions::default()
        },
        print: false,
        ..AbInitioCasciOptions::default()
    };
    let result = restricted_hartree_fock_casci_from_result(&rhf, &active_space, &options).unwrap();

    // PySCF 2.12.1, RHF-CASCI(2e,2o), identical geometry and STO-3G basis.
    assert!(
        (result.casci.states[0].energy - (-1.137_275_944_569_998)).abs() < 2.0e-9,
        "Behemoth CASCI energy = {:.15}, core = {:.15}",
        result.casci.states[0].energy,
        result.core_energy
    );
    assert!(result.correlation_energy < 0.0);
    assert!(result.core_orbitals.is_empty());
}

#[test]
fn h2_rks_orbitals_give_the_same_full_space_fci_energy() {
    let mut molecule = Molecule::new(
        "2
H2 at 1.4 bohr
H 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.740848
",
    )
    .charge(0)
    .multi(1)
    .basis("sto-3g");
    let rks = molecule
        .density_functional_closed_shell_pbe(&RksOptions {
            verbosity: 0,
            ..RksOptions::default()
        })
        .unwrap();
    let ao_eris = rks.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let result = restricted_kohn_sham_casci(
        &rks,
        ao_eris,
        &AbInitioCasciActiveSpace::new(vec![0, 1]),
        &dense_quiet_casci_options(),
    )
    .unwrap();

    // A full active space is invariant to the choice of orthonormal orbitals.
    assert!((result.result.casci.states[0].energy - (-1.137_275_944_569_998)).abs() < 2.0e-9);
    assert!((result.rks_reference_energy - rks.total_energy).abs() < 1.0e-14);
    assert!(
        (result.result.reference_energy - rks.total_energy).abs() > 1.0e-4,
        "the physical-Hamiltonian KS determinant energy must not be mislabeled as the DFT energy"
    );
    assert!(result.result.correlation_energy < 0.0);
}

#[test]
fn h2_rks_ri_casci_tracks_exact_casci() {
    let mut molecule = Molecule::new(
        "2
H2 at 1.4 bohr
H 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.740848
",
    )
    .basis("sto-3g");
    let rks = molecule
        .density_functional_closed_shell_pbe(&RksOptions {
            verbosity: 0,
            ..RksOptions::default()
        })
        .unwrap();
    let active_space = AbInitioCasciActiveSpace::new(vec![0, 1]);
    let exact = restricted_kohn_sham_casci(
        &rks,
        rks.packed_ao_electron_repulsion_integrals.as_ref().unwrap(),
        &active_space,
        &dense_quiet_casci_options(),
    )
    .unwrap();
    let ri = restricted_kohn_sham_ri_casci(
        &molecule,
        &rks,
        &active_space,
        &RiCasciOptions {
            casci: dense_quiet_casci_options(),
            ..RiCasciOptions::correlation("cc-pvdz-rifit")
        },
    )
    .unwrap();
    let error =
        (ri.result.result.casci.states[0].energy - exact.result.casci.states[0].energy).abs();
    assert!(error < 1.0e-3, "RKS RI-CASCI error = {error:.6e} Ha");
    assert_eq!(ri.rks_reference_energy, rks.total_energy);
}

#[test]
fn single_occupied_active_orbital_reconstructs_rhf_energy() {
    let mut molecule = Molecule::new(
        "2
H2 at 1.4 bohr
H 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.740848
",
    )
    .basis("sto-3g");
    let rhf = restricted_hartree_fock(&mut molecule, &quiet_rhf_options()).unwrap();
    let active_space = AbInitioCasciActiveSpace::new(vec![0]);
    let options = AbInitioCasciOptions {
        solver: CasciOptions {
            solver: SolverMode::Dense,
            ..CasciOptions::default()
        },
        print: false,
        ..AbInitioCasciOptions::default()
    };
    let result = restricted_hartree_fock_casci_from_result(&rhf, &active_space, &options).unwrap();
    assert!(
        (result.casci.states[0].energy - rhf.total_energy).abs() < 2.0e-9,
        "CASCI = {:.15}, RHF = {:.15}, core = {:.15}",
        result.casci.states[0].energy,
        rhf.total_energy,
        result.core_energy
    );
}

#[test]
fn explicit_active_spin_sector_must_conserve_electrons() {
    let space = AbInitioCasciActiveSpace::new(vec![0, 1]).with_spin_sector(2, 1);
    let error = space.validate_and_resolve_rhf(2, 1).unwrap_err();
    assert!(error.to_string().contains("RHF partition leaves 2"));
}

#[test]
fn water_sto3g_frozen_core_cas_2_2_matches_pyscf() {
    let mut molecule = Molecule::new(
        "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
",
    )
    .basis("sto-3g");
    let rhf = restricted_hartree_fock(&mut molecule, &quiet_rhf_options()).unwrap();
    let active_space = AbInitioCasciActiveSpace::new(vec![4, 5]);
    let options = AbInitioCasciOptions {
        solver: CasciOptions {
            solver: SolverMode::Dense,
            ..CasciOptions::default()
        },
        print: false,
        ..AbInitioCasciOptions::default()
    };
    let result = restricted_hartree_fock_casci_from_result(&rhf, &active_space, &options).unwrap();

    // PySCF 2.12.1 with ncore=4, CASCI(2e,2o), identical geometry/basis.
    assert!((result.casci.states[0].energy - (-74.959_709_282_989_024)).abs() < 3.0e-8);
    assert_eq!(result.core_orbitals, vec![0, 1, 2, 3]);
}

#[test]
fn oh_doublet_rohf_casci_full_and_frozen_core_match_pyscf() {
    let mut molecule = Molecule::new(
        "2
OH doublet
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.969700
",
    )
    .charge(0)
    .multi(2)
    .basis("sto-3g");
    let reference_options = quiet_rhf_options();
    let rohf = restricted_open_shell_hartree_fock(&mut molecule, &reference_options).unwrap();
    let ao_eris = build_packed_eris_for_reference(&mut molecule, &reference_options);
    let options = AbInitioCasciOptions {
        solver: CasciOptions {
            solver: SolverMode::Dense,
            build_dense_hamiltonian: true,
            ..CasciOptions::default()
        },
        print: false,
        ..AbInitioCasciOptions::default()
    };

    let full_space = AbInitioCasciActiveSpace::new((0..6).collect());
    let full =
        restricted_open_shell_hartree_fock_casci(&rohf, &ao_eris, &full_space, &options).unwrap();
    // PySCF 2.12.1, ROHF-CASCI(9e,6o), (n_alpha,n_beta)=(5,4).
    assert!(
        (full.casci.states[0].energy - (-74.387_134_126_948_18)).abs() < 4.0e-8,
        "Behemoth full-space ROHF-CASCI = {:.15}",
        full.casci.states[0].energy
    );
    assert!(full.core_orbitals.is_empty());
    assert_eq!(full.casci.n_alpha, 5);
    assert_eq!(full.casci.n_beta, 4);

    let frozen_core_space = AbInitioCasciActiveSpace::new((1..6).collect());
    let frozen_core =
        restricted_open_shell_hartree_fock_casci(&rohf, &ao_eris, &frozen_core_space, &options)
            .unwrap();
    // PySCF 2.12.1, one frozen core orbital, ROHF-CASCI(7e,5o).
    assert!(
        (frozen_core.casci.states[0].energy - (-74.387_100_650_262_58)).abs() < 4.0e-8,
        "Behemoth frozen-core ROHF-CASCI = {:.15}",
        frozen_core.casci.states[0].energy
    );
    assert_eq!(frozen_core.core_orbitals, vec![0]);
    assert_eq!(frozen_core.casci.n_alpha, 4);
    assert_eq!(frozen_core.casci.n_beta, 3);
}

#[test]
fn rohf_casci_rejects_an_inactive_singly_occupied_orbital() {
    let space = AbInitioCasciActiveSpace::new(vec![0, 1, 2, 3, 5]);
    let error = space.validate_and_resolve_rohf(6, 5, 4).unwrap_err();
    assert!(error.to_string().contains("singly occupied ROHF orbital 4"));
}

#[test]
fn frozen_core_oh_rohf_ri_casci_tracks_exact_casci() {
    let mut molecule = Molecule::new(
        "2
OH doublet
O 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.969700
",
    )
    .charge(0)
    .multi(2)
    .basis("sto-3g");
    let reference_options = quiet_rhf_options();
    let rohf = restricted_open_shell_hartree_fock(&mut molecule, &reference_options).unwrap();
    let exact_eris = build_packed_eris_for_reference(&mut molecule, &reference_options);
    let active_space = AbInitioCasciActiveSpace::new((1..6).collect());
    let solver_options = dense_quiet_casci_options();
    let exact = restricted_open_shell_hartree_fock_casci(
        &rohf,
        &exact_eris,
        &active_space,
        &solver_options,
    )
    .unwrap();
    let ri = restricted_open_shell_hartree_fock_ri_casci(
        &molecule,
        &rohf,
        &active_space,
        &RiCasciOptions {
            casci: solver_options,
            ..RiCasciOptions::correlation("cc-pvdz-rifit")
        },
    )
    .unwrap();
    let ri_energy = ri.result.casci.states[0].energy;
    let error = (ri_energy - exact.casci.states[0].energy).abs();
    assert!(
        error < 6.0e-4,
        "frozen-core OH RI-CASCI error = {error:.6e} Ha"
    );
    // PySCF 2.12.1 DF-ROHF-CASCI(7e,5o), cc-pVDZ-RI auxiliary basis.
    // The bundled fitting-basis normalization/order is independent, so this
    // cross-code gate is looser than the exact-CASCI regression above.
    assert!((ri_energy - (-74.387_578_168_865_25)).abs() < 1.0e-4);
    assert_eq!(ri.result.core_orbitals, vec![0]);
    assert_eq!(ri.auxiliary_role, RiCasciAuxiliaryRole::Correlation);
}

#[test]
fn jkfit_casci_accepts_an_ri_jk_rhf_reference_without_exact_eris() {
    let mut molecule = Molecule::new(
        "2
H2
H 0.000000 0.000000 0.000000
H 0.000000 0.000000 0.740848
",
    )
    .basis("def2-svp");
    let reference_options = RhfOptions {
        two_electron_mode: HartreeFockTwoElectronMode::Rijk(RiJkOptions::default()),
        verbosity: 0,
        ..RhfOptions::default()
    };
    let rhf = restricted_hartree_fock(&mut molecule, &reference_options).unwrap();
    assert!(rhf.packed_ao_electron_repulsion_integrals.is_none());
    let active_space = AbInitioCasciActiveSpace::new(vec![0, 1]);
    let ri = restricted_hartree_fock_ri_casci(
        &molecule,
        &rhf,
        &active_space,
        &RiCasciOptions {
            casci: dense_quiet_casci_options(),
            ..RiCasciOptions::coulomb_exchange("def2-universal-jkfit")
        },
    )
    .unwrap();

    let exact_eris = build_packed_eris_for_reference(&mut molecule, &reference_options);
    let exact = restricted_hartree_fock_casci(
        &rhf,
        &exact_eris,
        &active_space,
        &dense_quiet_casci_options(),
    )
    .unwrap();
    let error = (ri.result.casci.states[0].energy - exact.casci.states[0].energy).abs();
    assert!(error < 2.0e-4, "JKFIT CASCI error = {error:.6e} Ha");
    assert_eq!(ri.auxiliary_role, RiCasciAuxiliaryRole::CoulombExchange);
}

fn dense_quiet_casci_options() -> AbInitioCasciOptions {
    AbInitioCasciOptions {
        solver: CasciOptions {
            solver: SolverMode::Dense,
            ..CasciOptions::default()
        },
        print: false,
        ..AbInitioCasciOptions::default()
    }
}

fn quiet_rhf_options() -> RhfOptions {
    RhfOptions {
        verbosity: 0,
        ..RhfOptions::default()
    }
}
