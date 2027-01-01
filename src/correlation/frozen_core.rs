//! One definition of "the frozen core", shared by every correlated method.
//!
//! # Why this is a table and not a formula
//!
//! Freezing the core is a convention, not a derivation. Whether potassium's
//! `3s3p` counts as core or valence is a judgement about which correlations
//! matter for chemistry, and codes differ. Reproducing another program's number
//! therefore means reproducing its *table*, not reasoning from shell structure.
//!
//! The counts here are NWChem's atomic core defaults, which is also what PyBEST
//! uses (`pybest/data/elements.csv`, column `frozen_core`, summed per atom in
//! `occ_base.number_ncore`). Matching matters because PyBEST is what Behemoth's
//! pCCD is validated against, and a frozen-core disagreement shows up as an
//! energy difference of millihartrees -- easy to mistake for a bug in the
//! correlation treatment itself.
//!
//! # Why it lives here rather than in a method
//!
//! It was in three places and disagreed with itself. RI-MP2 carried an inline
//! chemical core defined only through argon; conventional MP2 had no automatic
//! mode at all and defaulted to all-electron; pCCD had neither. A user who
//! froze the core in one method and not another got numbers that are not
//! comparable, with nothing in the output to say so.
//!
//! # What "frozen" means, and what it does not
//!
//! The Hartree-Fock reference stays all-electron. Freezing changes only which
//! occupied orbitals enter the correlation treatment. The core still screens
//! the valence: a correct frozen-core method folds the core into an *inactive
//! Fock operator* and a constant core energy, rather than deleting it.

use anyhow::{bail, ensure, Result};

use crate::molecule::Molecule;

/// Core orbitals per element, indexed by atomic number; NWChem defaults.
///
/// Index 0 is unused so `CORE_ORBITALS[z]` reads directly. The pattern is `1s`
/// for Li-Ne, `1s2s2p` for Na-Ar, and `1s2s2p3s3p` for K-Kr. Note that the 3d
/// shell is *not* frozen for the transition metals, and that gallium through
/// krypton freeze nine rather than fourteen.
const CORE_ORBITALS: [usize; 37] = [
    0, // unused
    0, 0, // H  He
    1, 1, 1, 1, 1, 1, 1, 1, // Li Be B  C  N  O  F  Ne
    5, 5, 5, 5, 5, 5, 5, 5, // Na Mg Al Si P  S  Cl Ar
    9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, // K  Ca Sc Ti V  Cr Mn Fe Co Ni Cu Zn
    9, 9, 9, 9, 9, 9, // Ga Ge As Se Br Kr
];

/// Whether a basis (file name or path) is a core-valence set, `cc-pCVXZ` or
/// `cc-pwCVXZ` (with or without `aug-`), whose atoms are correlated
/// all-electron by the chemical-core policy.
pub fn is_core_valence_basis(name: &str) -> bool {
    let file = name.rsplit(['/', '\\']).next().unwrap_or(name).to_ascii_lowercase();
    file.contains("cc-pcv") || file.contains("cc-pwcv")
}

/// Chemical core orbitals of one element, `None` beyond krypton.
pub const fn element_core_orbitals(atomic_number: usize) -> Option<usize> {
    if atomic_number < CORE_ORBITALS.len() {
        Some(CORE_ORBITALS[atomic_number])
    } else {
        None
    }
}

/// Resolve a chemical-core request to a count of lowest occupied MOs.
///
/// All count-only consumers freeze the same energy-ordered prefix. When
/// only some core-bearing sites carry a core-valence basis, that prefix
/// need not be the cores of the other atoms. For example, the O 1s can
/// lie below C 1s even if the request was to correlate the O core only.
/// Refuse to turn such a selection into an ambiguous count. Ghost sites,
/// H/He and cores already absent through an ECP impose no constraint.
pub fn chemical_core_orbitals(molecule: &Molecule) -> Result<usize> {
    count_core_pairs(molecule, true)
}

/// Sum explicit, doubly occupied chemical-core pairs across real sites.
/// ECP electrons cannot enter an orbital calculation. The basis-aware
/// `auto` policy exempts core-valence sites. An explicit electron release
/// instead starts at the chemical boundary even in a core-valence basis,
/// so a user can correlate the outer core while keeping deeper pairs frozen.
fn count_core_pairs(molecule: &Molecule, basis_aware: bool) -> Result<usize> {
    let mut total = 0usize;
    let mut frozen_site = None;
    let mut correlated_site = None;
    for (index, atom) in molecule.atom.iter().enumerate() {
        if atom.ghost {
            continue;
        }
        let z = atom.nproton as usize;
        let core_valence = basis_aware && is_core_valence_basis(&atom.basis.name);
        // An ECP removes electron pairs from the reference itself. An
        // all-core-valence calculation needs no tabulated count, even
        // beyond Kr, where an automatic positive count is undefined.
        let removed = atom
            .ecp
            .as_ref()
            .map_or(0, |ecp| ecp.core_electrons as usize / 2);
        let explicit = element_core_orbitals(z).map(|n| n.saturating_sub(removed));
        if explicit == Some(0) {
            continue;
        }
        if core_valence {
            correlated_site.get_or_insert(index);
        } else if let Some(count) = explicit {
            frozen_site.get_or_insert(index);
            total += count;
        } else {
            bail!(
                "the chemical-core table is defined for H-Kr, but atom {} has atomic \
                 number {z}. Supply an explicit frozen-core count instead",
                index + 1
            );
        }
    }
    if let (Some(freeze), Some(correlate)) = (frozen_site, correlated_site) {
        let a = &molecule.atom[freeze];
        let b = &molecule.atom[correlate];
        bail!(
            "ambiguous automatic frozen core with mixed core-valence and valence bases. \
             Freezing the lowest {total} occupied orbital(s) cannot guarantee freezing the core \
             on atom {} ({} {}) while correlating it on atom {} ({} {}). Use frozen_core = none \
             for all explicit electrons, an explicit count after checking MO ordering, or explicit \
             occupied MO indices where supported",
            freeze + 1,
            a.element,
            a.basis.name,
            correlate + 1,
            b.element,
            b.basis.name
        );
    }
    Ok(total)
}

/// How a method should choose its frozen occupied orbitals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrozenCorePolicy {
    /// Correlate every explicitly represented electron.
    AllElectron,
    /// Freeze each atom's chemical core, NWChem/PyBEST convention.
    ChemicalCore,
    /// Freeze exactly this many of the lowest occupied orbitals.
    LowestOccupied(usize),
    /// Restore this many electrons from the top of the explicit chemical
    /// core. This molecular count must represent complete electron pairs.
    /// No atom-specific or angular-momentum assignment is implied.
    UnfreezeElectrons(usize),
}

impl Default for FrozenCorePolicy {
    /// Chemical core.
    ///
    /// Core correlation is very nearly constant across the geometries and
    /// reactions a chemist compares, so freezing it shifts total energies while
    /// leaving the differences that are actually wanted almost untouched -- at
    /// a real saving, because the correlated space shrinks.
    fn default() -> Self {
        Self::ChemicalCore
    }
}

impl std::fmt::Display for FrozenCorePolicy {
    /// Write the canonical input spelling, keeping electron counts distinct
    /// from the legacy absolute count of frozen spatial orbitals.
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ChemicalCore => out.write_str("auto"),
            Self::AllElectron => out.write_str("none"),
            Self::LowestOccupied(n) => write!(out, "{n}"),
            Self::UnfreezeElectrons(n) => write!(out, "unfreeze({n}e)"),
        }
    }
}

impl FrozenCorePolicy {
    /// A shared frozen core removes one alpha and one beta electron per
    /// occupied orbital. Reject odd counts both in text and via the Rust API.
    fn validate_release(electrons: usize) -> Result<()> {
        ensure!(
            electrons % 2 == 0,
            "unfreeze({electrons}e) must restore an even number of electrons (complete core pairs)"
        );
        Ok(())
    }

    /// Number of lowest spatial orbitals to exclude, before a method checks
    /// its available occupied space. Used also by RI-MP2 and open-shell PT2.
    /// For an explicit release, use the elemental table with ECP pairs
    /// removed. Never saturate an excessive request into all-electron PT2.
    pub(crate) fn requested_orbitals(&self, molecule: &Molecule) -> Result<usize> {
        match self {
            Self::AllElectron => Ok(0),
            Self::ChemicalCore => chemical_core_orbitals(molecule),
            Self::LowestOccupied(count) => Ok(*count),
            Self::UnfreezeElectrons(electrons) => {
                Self::validate_release(*electrons)?;
                let pairs = count_core_pairs(molecule, false)?;
                ensure!(
                    electrons / 2 <= pairs,
                    "{self} exceeds the explicit chemical core of {} electrons ({pairs} pairs) \
                     in this molecule. ECP electrons cannot be restored",
                    2 * pairs
                );
                Ok(pairs - electrons / 2)
            }
        }
    }

    /// Resolves the policy against a molecule to a concrete orbital count.
    ///
    /// `occupied_orbitals` is the reference's doubly occupied count; freezing
    /// all of them is refused, since a correlation treatment with an empty
    /// occupied space returns zero and looks converged.
    pub fn frozen_occupied(
        &self,
        molecule: &Molecule,
        occupied_orbitals: usize,
    ) -> Result<usize> {
        let frozen = self.requested_orbitals(molecule)?;
        if frozen >= occupied_orbitals {
            bail!(
                "freezing {frozen} occupied orbitals leaves nothing to correlate out of \
                 {occupied_orbitals}; request all-electron or a smaller count"
            );
        }
        Ok(frozen)
    }

    /// Parses an input-file or command-line spelling.
    ///
    /// Bare integers are absolute orbital counts. The explicit form
    /// `unfreeze(8e)` restores eight electrons from the chemical core.
    /// Parentheses are part of the value. The electron suffix is optional.
    pub fn parse(value: &str) -> Result<Self> {
        let trimmed = value.trim().to_ascii_lowercase();
        if let Some(inner) = trimmed
            .strip_prefix("unfreeze(")
            .and_then(|v| v.strip_suffix(')'))
        {
            let digits = inner.trim();
            let digits = digits.strip_suffix('e').unwrap_or(digits).trim_end();
            let electrons = digits
                .parse::<usize>()
                .ok()
                .filter(|_| digits.bytes().all(|c| c.is_ascii_digit()))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "expected an electron count such as `unfreeze(8e)`, got `{value}`"
                    )
                })?;
            Self::validate_release(electrons)?;
            return Ok(Self::UnfreezeElectrons(electrons));
        }
        match trimmed.as_str() {
            "auto" | "automatic" | "chemical" | "chemical-core" | "chemical_core" | "true"
            | "yes" | "on" => Ok(Self::ChemicalCore),
            "none" | "all-electron" | "all_electron" | "allelectron" | "false" | "no" | "off" => {
                Ok(Self::AllElectron)
            }
            _ => match trimmed.parse::<usize>() {
                Ok(count) => Ok(Self::LowestOccupied(count)),
                Err(_) => bail!(
                    "expected `auto`, `none`, an orbital count or `unfreeze(Ne)` in electrons, \
                     got `{value}`"
                ),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn molecule(xyz: &str) -> Molecule {
        let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis("sto-3g");
        molecule.flatten_atom_orbital_info_for_hamiltonian();
        molecule
    }

    const WATER: &str =
        "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";

    #[test]
    fn the_counts_match_the_nwchem_table_pybest_uses() {
        // Water is the case that matters: it is what pCCD is validated on, so a
        // disagreement here is a disagreement with PyBEST.
        assert_eq!(chemical_core_orbitals(&molecule(WATER)).unwrap(), 1);
        assert_eq!(
            chemical_core_orbitals(&molecule("2
hcl
H 0.0 0.0 0.0
Cl 0.0 0.0 1.27
")).unwrap(),
            5,
            "chlorine freezes 1s2s2p"
        );
        assert_eq!(
            chemical_core_orbitals(&molecule("2
hbr
H 0.0 0.0 0.0
Br 0.0 0.0 1.41
")).unwrap(),
            9,
            "bromine freezes 1s2s2p3s3p, not the 3d shell"
        );
        assert_eq!(element_core_orbitals(1), Some(0), "hydrogen has no core");
        assert_eq!(element_core_orbitals(37), None, "beyond krypton is undefined");
    }

    #[test]
    fn the_policies_resolve_and_refuse_sensibly() {
        let water = molecule(WATER);
        assert_eq!(
            FrozenCorePolicy::ChemicalCore
                .frozen_occupied(&water, 5)
                .unwrap(),
            1
        );
        assert_eq!(
            FrozenCorePolicy::AllElectron
                .frozen_occupied(&water, 5)
                .unwrap(),
            0
        );
        assert_eq!(
            FrozenCorePolicy::LowestOccupied(3)
                .frozen_occupied(&water, 5)
                .unwrap(),
            3
        );
        // Freezing every occupied orbital must fail loudly: a correlation
        // energy of exactly zero otherwise looks like a converged result.
        assert!(FrozenCorePolicy::LowestOccupied(5)
            .frozen_occupied(&water, 5)
            .is_err());
    }

    #[test]
    fn the_spellings_a_user_would_write_all_parse() {
        for word in ["auto", "AUTOMATIC", "chemical_core", "true", "on"] {
            assert_eq!(
                FrozenCorePolicy::parse(word).unwrap(),
                FrozenCorePolicy::ChemicalCore,
                "{word}"
            );
        }
        for word in ["none", "all-electron", "false", "off"] {
            assert_eq!(
                FrozenCorePolicy::parse(word).unwrap(),
                FrozenCorePolicy::AllElectron,
                "{word}"
            );
        }
        assert_eq!(
            FrozenCorePolicy::parse(" 4 ").unwrap(),
            FrozenCorePolicy::LowestOccupied(4)
        );
        assert!(FrozenCorePolicy::parse("core-ish").is_err());
    }
}

#[cfg(test)]
#[path = "frozen_core_release_tests.rs"]
mod release_tests;

#[cfg(test)]
#[path = "frozen_core_mixed_tests.rs"]
mod mixed_tests;

#[cfg(test)]
mod core_valence_tests {
    use super::is_core_valence_basis;

    #[test]
    fn core_valence_basis_names_are_recognised() {
        for name in ["cc-pCVDZ", "/basis/cc-pcvtz", "aug-cc-pwCVQZ", "cc-pwcvdz"] {
            assert!(is_core_valence_basis(name), "{name}");
        }
        for name in ["cc-pVDZ", "/x/aug-cc-pvtz", "def2-svp", "6-31g*", "cc-pvdz-rifit"] {
            assert!(!is_core_valence_basis(name), "{name}");
        }
    }
}
