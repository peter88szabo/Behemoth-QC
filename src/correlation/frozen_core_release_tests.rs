//! Explicit electron releases must have identical meanings in all methods.
//! The tests below resolve orbital spaces without performing an SCF.
use super::*;
use crate::correlation::mp2::frozen_core::FrozenCoreSelection;
use crate::correlation::ri_mp2::{RiFrozenCoreSelection, RiMp2Options};

/// The suffix names electrons. A bare integer remains the original
/// absolute number of spatial orbitals to leave frozen.
#[test]
fn absolute_and_relative_counts_have_distinct_units() -> Result<()> {
    use FrozenCorePolicy::*;
    for (input, policy) in [
        ("auto", ChemicalCore),
        ("none", AllElectron),
        ("0", LowestOccupied(0)),
        ("10", LowestOccupied(10)),
        ("unfreeze(10e)", UnfreezeElectrons(10)),
        ("UNFREEZE(8E)", UnfreezeElectrons(8)),
        ("unfreeze(6)", UnfreezeElectrons(6)),
        ("unfreeze(0e)", UnfreezeElectrons(0)),
    ] {
        assert_eq!(FrozenCorePolicy::parse(input)?, policy);
        assert_eq!(FrozenCorePolicy::parse(&policy.to_string())?, policy);
    }
    for bad in [
        "unfreeze(1e)",
        "unfreeze(3)",
        "unfreeze(-2e)",
        "unfreeze(+2e)",
        "unfreeze(e)",
        "unfreeze()",
        "unfreeze(2ee)",
        "unfreeze(4e",
        "10e",
    ] {
        assert!(FrozenCorePolicy::parse(bad).is_err(), "{bad}");
    }
    Ok(())
}

/// CH3Cl supplies six chemical-core pairs across two atoms. Restoring
/// ten electrons leaves only one pair frozen for both MP2 and RI-MP2.
#[test]
fn release_uses_one_molecular_count_and_survives_ri_conversion() -> Result<()> {
    let mut mol = Molecule::new(
        "5
chloromethane
C   0.000  0.000  0.000
Cl  0.000  0.000  1.780
H   1.030  0.000 -0.360
H  -0.515  0.892 -0.360
H  -0.515 -0.892 -0.360
",
    )
    .basis("def2-svp");
    let policy = FrozenCorePolicy::parse("unfreeze(10e)")?;
    assert_eq!(chemical_core_orbitals(&mol)?, 6);
    assert_eq!(
        FrozenCorePolicy::parse("10")?.frozen_occupied(&mol, 13)?,
        10
    );
    assert_eq!(policy.frozen_occupied(&mol, 13)?, 1);
    // A core-valence basis makes auto correlate the whole explicit core.
    // The user can still freeze a *part* of it. Vary only the label read
    // by the policy here. The ECP test below uses actual basis/ECP records.
    for site in &mut mol.atom {
        site.basis.name = "cc-pCVTZ".into();
    }
    assert_eq!(chemical_core_orbitals(&mol)?, 0);
    for (n, remaining) in [(0, 6), (8, 2), (10, 1), (12, 0)] {
        let release = FrozenCorePolicy::UnfreezeElectrons(n);
        assert_eq!(release.frozen_occupied(&mol, 13)?, remaining);
        let ri = RiMp2Options {
            frozen_core: release.into(),
            ..Default::default()
        };
        assert_eq!(
            ri.resolved_selection(&mol)?,
            FrozenCoreSelection::LowestOccupied(remaining)
        );
    }
    for n in [1, 13, 14, usize::MAX - 1] {
        assert!(FrozenCorePolicy::UnfreezeElectrons(n)
            .frozen_occupied(&mol, 13)
            .is_err());
        let ri = RiMp2Options {
            frozen_core: RiFrozenCoreSelection::UnfreezeElectrons(n),
            ..Default::default()
        };
        assert!(ri.resolved_selection(&mol).is_err());
    }
    assert!(policy.frozen_occupied(&mol, 1).is_err());
    Ok(())
}

/// The K-Kr core ends at 3p. In Fe, 3d electrons are active already.
/// Correlating eight more electrons leaves the five 1s, 2s and 2p pairs.
#[test]
fn first_row_transition_metal_core_ends_before_three_d() -> Result<()> {
    let fe = Molecule::new(
        "1
Fe
Fe 0 0 0
",
    )
    .multi(5)
    .basis("def2-svp");
    assert_eq!(FrozenCorePolicy::ChemicalCore.frozen_occupied(&fe, 11)?, 9);
    assert_eq!(
        FrozenCorePolicy::UnfreezeElectrons(8).frozen_occupied(&fe, 11)?,
        5
    );
    Ok(())
}

/// The Kr pseudopotential replaces ten of the eighteen nominal core
/// electrons. A ghost carbon cannot supply another pair for release.
#[test]
fn cannot_restore_ecp_or_ghost_electrons() -> Result<()> {
    let kr = Molecule::new(
        "2
Kr with a ghost centre
Kr    0 0 0
Gh(C) 0 0 3
",
    )
    .basis_by_atom(&["cc-pwcvdz-pp".into(), "cc-pvdz".into()])?;
    assert_eq!(kr.atom[0].ecp.as_ref().unwrap().core_electrons, 10);
    assert_eq!(chemical_core_orbitals(&kr)?, 0);
    let resolve = |n| FrozenCorePolicy::UnfreezeElectrons(n).frozen_occupied(&kr, 13);
    assert_eq!(resolve(0)?, 4);
    assert_eq!(resolve(6)?, 1);
    assert_eq!(resolve(8)?, 0);
    assert!(resolve(10).unwrap_err().to_string().contains("8 electrons"));
    Ok(())
}
