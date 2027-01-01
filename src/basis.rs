//! Portable, read-only molecular basis catalogue.
//!
//! Each record has its own role. An orbital basis can also contain a
//! matching scalar effective core potential. The auxiliary functions are
//! used only for the corresponding Coulomb or correlation fit.
//! The binary and library share one catalogue. Optional local dual fits
//! and extra element records require explicit selection of a data directory.

mod local_fits;

use anyhow::{bail, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    Orbital,
    Auxiliary,
}

use Role::*;

macro_rules! catalogue {
    ( $( $name:literal => $kind:ident, )* ) => {
        /// Names are lowercase and sorted for the CLI and host applications.
        pub const CATALOGUE: &[(&str, Role)] = &[$(($name, $kind)),*];
        static TEXT: &[&str] = &[$(include_str!(concat!("../basis/", $name))),*];
    }
}

catalogue! {
    "3-21g" => Orbital,
    "6-31g" => Orbital,
    "6-31g_st" => Orbital,
    "6-31g_st_st" => Orbital,
    "aug-cc-pv5z-pp" => Orbital,
    "aug-cc-pv5z-rifit" => Auxiliary,
    "aug-cc-pvdz" => Orbital,
    "aug-cc-pvdz-pp" => Orbital,
    "aug-cc-pvdz-rifit" => Auxiliary,
    "aug-cc-pvqz" => Orbital,
    "aug-cc-pvqz-pp" => Orbital,
    "aug-cc-pvqz-rifit" => Auxiliary,
    "aug-cc-pvtz" => Orbital,
    "aug-cc-pvtz-pp" => Orbital,
    "aug-cc-pvtz-rifit" => Auxiliary,
    "aug-cc-pwcv5z-pp" => Orbital,
    "aug-cc-pwcv5z-ri_mrcc" => Auxiliary,
    "aug-cc-pwcvdz-pp" => Orbital,
    "aug-cc-pwcvdz-ri_mrcc" => Auxiliary,
    "aug-cc-pwcvqz-pp" => Orbital,
    "aug-cc-pwcvqz-ri_mrcc" => Auxiliary,
    "aug-cc-pwcvtz-pp" => Orbital,
    "aug-cc-pwcvtz-ri_mrcc" => Auxiliary,
    "aug-pc-0" => Orbital,
    "aug-pc-1" => Orbital,
    "aug-pc-2" => Orbital,
    "aug-pc-3" => Orbital,
    "aug-pc-4" => Orbital,
    "aug-seg-cc-pv5z-pp" => Orbital,
    "aug-seg-cc-pvdz-pp" => Orbital,
    "aug-seg-cc-pvqz-pp" => Orbital,
    "aug-seg-cc-pvtz-pp" => Orbital,
    "aug-seg-cc-pwcv5z-pp" => Orbital,
    "aug-seg-cc-pwcvdz-pp" => Orbital,
    "aug-seg-cc-pwcvqz-pp" => Orbital,
    "aug-seg-cc-pwcvtz-pp" => Orbital,
    "cc-pcvdz-f12-ri_mrcc" => Auxiliary,
    "cc-pcvqz-f12-ri_mrcc" => Auxiliary,
    "cc-pcvtz-f12-ri_mrcc" => Auxiliary,
    "cc-pv5z-pp" => Orbital,
    "cc-pv5z-ri-jk_mrcc" => Auxiliary,
    "cc-pv5z-ri_mrcc" => Auxiliary,
    "cc-pvdz" => Orbital,
    "cc-pvdz-pp" => Orbital,
    "cc-pvdz-ri-jk_mrcc" => Auxiliary,
    "cc-pvdz-ri_mrcc" => Auxiliary,
    "cc-pvdz-rifit" => Auxiliary,
    "cc-pvqz" => Orbital,
    "cc-pvqz-pp" => Orbital,
    "cc-pvqz-ri-jk_mrcc" => Auxiliary,
    "cc-pvqz-ri_mrcc" => Auxiliary,
    "cc-pvqz-rifit" => Auxiliary,
    "cc-pvtz" => Orbital,
    "cc-pvtz-pp" => Orbital,
    "cc-pvtz-ri-jk_mrcc" => Auxiliary,
    "cc-pvtz-ri_mrcc" => Auxiliary,
    "cc-pvtz-rifit" => Auxiliary,
    "cc-pvtz-unc" => Orbital,
    "cc-pwcv5z-pp" => Orbital,
    "cc-pwcvdz-pp" => Orbital,
    "cc-pwcvqz-pp" => Orbital,
    "cc-pwcvtz-pp" => Orbital,
    "crenbl" => Orbital,
    "crenbs" => Orbital,
    "def2-msvp-pbeh3c" => Orbital,
    "def2-mtzvp-b973c" => Orbital,
    "def2-mtzvpp-r2scan3c" => Orbital,
    "def2-qzvp" => Orbital,
    "def2-qzvp-rifit" => Auxiliary,
    "def2-qzvpd" => Orbital,
    "def2-qzvpp" => Orbital,
    "def2-qzvpp-rifit" => Auxiliary,
    "def2-qzvppd" => Orbital,
    "def2-qzvppd-rifit" => Auxiliary,
    "def2-sv(p)" => Orbital,
    "def2-sv(p)-jkfit" => Auxiliary,
    "def2-sv(p)-rifit" => Auxiliary,
    "def2-svp" => Orbital,
    "def2-svp-rifit" => Auxiliary,
    "def2-svpd" => Orbital,
    "def2-svpd-rifit" => Auxiliary,
    "def2-tzvp" => Orbital,
    "def2-tzvp-rifit" => Auxiliary,
    "def2-tzvpd" => Orbital,
    "def2-tzvpd-rifit" => Auxiliary,
    "def2-tzvpp" => Orbital,
    "def2-tzvpp-rifit" => Auxiliary,
    "def2-tzvppd" => Orbital,
    "def2-tzvppd-rifit" => Auxiliary,
    "def2-universal-jfit" => Auxiliary,
    "def2-universal-jkfit" => Auxiliary,
    "dhf-qzvp" => Orbital,
    "dhf-qzvpp" => Orbital,
    "dhf-sv(p)" => Orbital,
    "dhf-svp" => Orbital,
    "dhf-tzvp" => Orbital,
    "dhf-tzvpp" => Orbital,
    "grimme-vdzp" => Orbital,
    "lanl08" => Orbital,
    "lanl08(d)" => Orbital,
    "lanl08(f)" => Orbital,
    "lanl08+" => Orbital,
    "lanl2dz" => Orbital,
    "lanl2dzdp" => Orbital,
    "lanl2tz" => Orbital,
    "lanl2tz+" => Orbital,
    "lanl2tzf" => Orbital,
    "minix" => Orbital,
    "mod-lanl2dz" => Orbital,
    "pc-0" => Orbital,
    "pc-1" => Orbital,
    "pc-2" => Orbital,
    "pc-3" => Orbital,
    "pc-4" => Orbital,
    "pob-tzvp" => Orbital,
    "psbkjc" => Orbital,
    "sbkjc-polarized-(p,2d)---lfk" => Orbital,
    "sbkjc-vdz" => Orbital,
    "seg-cc-pv5z-pp" => Orbital,
    "seg-cc-pvdz-pp" => Orbital,
    "seg-cc-pvqz-pp" => Orbital,
    "seg-cc-pvtz-pp" => Orbital,
    "seg-cc-pwcv5z-pp" => Orbital,
    "seg-cc-pwcvdz-pp" => Orbital,
    "seg-cc-pwcvqz-pp" => Orbital,
    "seg-cc-pwcvtz-pp" => Orbital,
    "sto-3g" => Orbital,
    "sto-4g" => Orbital,
    "sto-5g" => Orbital,
    "sto-6g" => Orbital,
    "stuttgart-rlc" => Orbital,
    "stuttgart-rsc-1997" => Orbital,
}

/// Return usable names for both front ends, including locally supplied dual
/// fits only when the corresponding records can be read in this process.
pub fn available() -> Vec<(&'static str, Role)> {
    let mut list = CATALOGUE.to_vec();
    for name in local_fits::DUAL {
        if data(name, Auxiliary).is_ok() {
            list.push((name, Auxiliary));
        }
    }
    list.sort_unstable_by_key(|&(name, _)| name);
    list
}

/// Read a registered basis by its name. Fails if a fitting basis
/// is passed as an orbital basis or if a name is missing.
pub fn data(name: &str, role: Role) -> Result<&'static str> {
    let name = name.trim().to_ascii_lowercase().replace('*', "_st");
    let index = CATALOGUE
        .binary_search_by_key(&name.as_str(), |&(n, _)| n)
        .ok();
    if let Some(i) = index {
        if CATALOGUE[i].1 != role {
            bail!("basis '{name}' is {:?}, expected {role:?}", CATALOGUE[i].1);
        }
    }
    let mut text = index.map(|i| TEXT[i]);
    if role == Auxiliary {
        text = local_fits::resolve(&name, text)?;
    }
    text.ok_or_else(|| {
        anyhow::anyhow!(
            "unknown {role:?} basis '{name}'. Use --list basis or --list aux for available names"
        )
    })
}

/// Keep the fast boolean catalogue query for automatic fit selection.
/// A fit selected for an actual job must also diagnose missing local data.
pub(crate) fn require_fit<'a>(
    name: &str,
    purpose: &str,
    elements: impl Iterator<Item = &'a str> + Clone,
) -> Result<()> {
    use crate::utils::{ghost_atoms::ghost_element, read_basis::auxiliary_covers};
    if auxiliary_covers(name, elements.clone()) {
        return Ok(());
    }
    // Surface the original lookup error (including a missing dual fit).
    data(name, Auxiliary)?;
    for symbol in elements {
        if !auxiliary_covers(name, [symbol]) {
            let ghost = ghost_element(symbol);
            let element = ghost.as_deref().unwrap_or(symbol);
            if let Some(hint) = local_fits::missing_element(name, element) {
                bail!("{purpose} basis '{name}' is incomplete. {hint}");
            }
            bail!("{purpose} basis '{name}' does not cover element {element}");
        }
    }
    bail!("{purpose} basis '{name}' has no usable elements")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tables_are_sorted_and_have_the_advertised_role() {
        for &(name, role) in CATALOGUE {
            let text = data(name, role).unwrap();
            assert!(text.contains(if role == Orbital {
                "$basis"
            } else {
                "$aux_basis"
            }));
        }
        assert!(data("def2-universal-jkfit", Orbital).is_err());
        assert!(data("def2-svp", Auxiliary).is_err());
        assert_eq!(
            data("6-31G**", Orbital).unwrap(),
            data("6-31g_st_st", Orbital).unwrap()
        );
    }
}

#[cfg(test)]
mod extended_catalogue {
    use super::*;
    use crate::utils::read_basis::parse_qchem_basis;

    #[test]
    fn cc_pvtz_unc_contains_only_individual_uncontracted_shells() {
        let name = "cc-pVTZ-unc";
        let text = data(name, Orbital).unwrap();
        let symbols = text
            .lines()
            .filter_map(|line| line.strip_suffix("     0"))
            .collect::<Vec<_>>();
        assert_eq!(symbols.len(), 35);
        for symbol in symbols {
            let shells = parse_qchem_basis(text, name, "basis", symbol).unwrap();
            assert!(!shells.is_empty());
            for shell in shells {
                assert_eq!(shell.coefficients, [1.]);
                assert_eq!(shell.exponents.len(), 1);
                assert!(shell.exponents[0] > 0.);
            }
        }
        assert!(data(name, Auxiliary).is_err());
    }

    #[test]
    fn fitted_families_parse_every_published_shell() {
        let mut count = 0;
        for &(name, role) in CATALOGUE {
            if !name.ends_with("_mrcc")
                && !(name.starts_with("aug-cc-pv") && name.ends_with("-rifit"))
            {
                continue;
            }
            assert_eq!(role, Auxiliary);
            let text = data(name, Auxiliary).unwrap();
            assert!(data(name, Orbital).is_err());
            for sym in text.lines().filter_map(|l| l.strip_suffix("     0")) {
                let shells = parse_qchem_basis(text, name, "aux_basis", sym).unwrap();
                assert!(!shells.is_empty(), "{name} {sym}");
                for shell in shells {
                    assert!(shell.exponents.iter().all(|&x| x.is_finite() && x > 0.));
                    assert_eq!(shell.exponents.len(), shell.coefficients.len());
                }
            }
            count += 1;
        }
        assert_eq!(count, 19);
    }
}
