//! Selection regressions for a policy that returns a number of occupied
//! MOs. A count cannot specify an arbitrary subset of atom-local cores.
use super::*;
use crate::correlation::mp2::frozen_core::{FrozenCoreOrbitalSpaces, FrozenCoreSelection};
use crate::correlation::ri_mp2::{RiFrozenCoreSelection, RiMp2Options};

/// In CO the two possible mixed assignments both used to return one,
/// even though they designate different 1s orbitals. Use real atom and
/// basis records and vary only the basis label read by the core policy.
#[test]
fn carbon_oxygen_assignments_require_an_unambiguous_selection() -> Result<()> {
    let mut co = Molecule::new(
        "2
CO
C 0 0 0
O 0 0 1.14
",
    )
    .basis("cc-pvdz");
    assert_eq!(chemical_core_orbitals(&co)?, 2);
    for cv in 0..2 {
        co.atom[cv].basis.name = "cc-pCVDZ".into();
        co.atom[1 - cv].basis.name = "cc-pVDZ".into();
        let err = FrozenCorePolicy::ChemicalCore
            .frozen_occupied(&co, 7)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("mixed") && err.contains("C cc-") && err.contains("O cc-"),
            "{err}"
        );
        assert!(RiMp2Options::default().resolved_selection(&co).is_err());
        assert_eq!(FrozenCorePolicy::AllElectron.frozen_occupied(&co, 7)?, 0);
        assert_eq!(
            FrozenCorePolicy::LowestOccupied(1).frozen_occupied(&co, 7)?,
            1
        );
        // Model the occupied ordering O 1s then C 1s. Explicit selection
        // can express either choice without silently becoming a prefix.
        let frozen = FrozenCoreSelection::OccupiedMoIndices(vec![cv]);
        let ri = RiMp2Options {
            frozen_core: RiFrozenCoreSelection::Explicit(frozen),
            ..Default::default()
        };
        let selection = ri.resolved_selection(&co)?;
        let space = FrozenCoreOrbitalSpaces::from_selection(&selection, 7, 10)?;
        assert_eq!(space.frozen_occupied(), &[cv]);
    }
    co.atom[0].basis.name = "aug-cc-pwCVTZ".into();
    assert_eq!(chemical_core_orbitals(&co)?, 0);
    Ok(())
}

/// Use actual bundled orbital/ECP pairs. The 10-electron Br ECP leaves
/// part of the conventional core explicit. The Na ECP removes all of it.
/// Neither a ghost nor a hydrogen can impose an incompatible core choice.
#[test]
fn mixed_policy_counts_only_core_orbitals_present_in_the_density() -> Result<()> {
    let molecule = |symbol: &str, basis: &str| {
        Molecule::new(&format!(
            "2
mixed
Br 0 0 0
{symbol} 0 0 2
"
        ))
        .basis_by_atom(&["cc-pwcvdz-pp".into(), basis.into()])
    };
    let mixed = molecule("C", "cc-pvdz")?;
    assert_eq!(mixed.atom[0].ecp.as_ref().unwrap().core_electrons, 10);
    assert!(chemical_core_orbitals(&mixed)
        .unwrap_err()
        .to_string()
        .contains("mixed"));
    for (symbol, basis) in [("Na", "lanl2dz"), ("H", "cc-pvdz"), ("Gh(C)", "cc-pvdz")] {
        assert_eq!(chemical_core_orbitals(&molecule(symbol, basis)?)?, 0);
    }
    let mut light = Molecule::new(
        "2
CH
C 0 0 0
H 0 0 1.1
",
    )
    .basis("sto-3g");
    light.atom[1].basis.name = "cc-pCVDZ".into();
    assert_eq!(chemical_core_orbitals(&light)?, 1);
    Ok(())
}
