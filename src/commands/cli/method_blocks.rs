//! Resolve settings in e.g. @casscf and @gw to their internal names.
//! Reject duplicate spellings so every setting has one source.

use anyhow::{bail, Result};
use behemoth::input_file::BehemothInput;

struct MethodBlock {
    name: &'static str,
    /// A setting `k` is the first known `prefix + k`, in this order.
    prefixes: &'static [&'static str],
    /// Settings whose internal name has no prefix.
    bare: &'static [&'static str],
    methods: &'static str,
}

/// `@gw` comes before `@bse` and `@rpa`: a top-level `gw_*` name belongs to
/// it. `@bse` and `@rpa` also reach the `gw_*` settings, because BSE runs on
/// a GW and the RPA family shares the GW response settings (fitting basis,
/// frozen core, quadrature).
const BLOCKS: &[MethodBlock] = &[
    MethodBlock { name: "dft", prefixes: &["dft_"], bare: &[], methods: "DFT density and range-parameter controls" },
    MethodBlock { name: "double_hybrid", prefixes: &["double_hybrid_"], bare: &[], methods: "B2PLYP, B2GP-PLYP, B2K-PLYP, B2T-PLYP, B2NC-PLYP, mPW2PLYP, mPW2K-PLYP, mPW2NC-PLYP, PBE0-DH, PBE-QIDH, PBE0-2, SOS1-PBE-QIDH, SOS0-PBE0-2, LS1DH-PBE, B2PI-PLYP, DSD-BLYP-D3(BJ), DSD-PBEP86-D3(BJ), revDSD-PBEP86-D4 and revDOD-PBEP86-D4" },
    MethodBlock {
        name: "gw",
        prefixes: &["gw_"],
        bare: &["frontier_orbitals", "orbital_window"],
        methods: "G0W0, evGW, evGW0, qsGW and GalMig",
    },
    MethodBlock { name: "bse", prefixes: &["bse_", "gw_"], bare: &[], methods: "BSE and the GW under it" },
    MethodBlock {
        name: "rpa",
        prefixes: &["rpa_", "acfd_", "ring_", "gw_"],
        bare: &[],
        methods: "dRPA, phRPAx, ACFD, the ring series and RPA spectra",
    },
    MethodBlock {
        name: "casscf",
        prefixes: &["casscf_"],
        bare: &["active_space", "initguess", "initguess_file"],
        methods: "CASSCF",
    },
    MethodBlock { name: "nevpt2", prefixes: &["nevpt2_"], bare: &[], methods: "SC-/PC-/QD-NEVPT2" },
    MethodBlock { name: "ac", prefixes: &["ac_"], bare: &[], methods: "AC0, ACn and ffAC0" },
    MethodBlock { name: "adc2", prefixes: &["adc2_"], bare: &[], methods: "ADC(2), SCS-ADC(2), SOS-ADC(2) and their RI forms" },
    MethodBlock { name: "cc2", prefixes: &["cc2_"], bare: &[], methods: "CC2 and RI-CC2" },
    MethodBlock { name: "eom", prefixes: &["eom_"], bare: &[], methods: "EOM-CCSD, RI-EOM-CCSD and EOM-CCSD*" },
    MethodBlock { name: "ccsd", prefixes: &["ccsd_"], bare: &[], methods: "CCSD, CCSD(T), UCCSD and UCCSD(T)" },
    MethodBlock { name: "mp2", prefixes: &["mp2_"], bare: &[], methods: "MP2, RI-MP2, UMP2 and RI-UMP2" },
    MethodBlock { name: "pccd", prefixes: &["pccd_"], bare: &[], methods: "pCCD (orbital-optimised by default)" },
    MethodBlock {
        name: "tddft",
        prefixes: &["tddft_"],
        bare: &[],
        methods: "TDDFT, TDDFT-TDA and spin-flip TDA, and the excited state of emission, MECI, opt and MD",
    },
    MethodBlock { name: "stda", prefixes: &["stddft_", "stda_"], bare: &["xtb4stda_executable"], methods: "sTDA and sTD-DFT" },
];

/// Block settings that moved elsewhere, and where: (block, setting, replacement).
const RETIRED_SETTINGS: &[(&str, &str, &str)] = &[
    ("ccsd", "integrals", "the integrals are part of the method name: CCSD(T), RI-CCSD(T) or CD-CCSD(T)"),
    ("ccsd", "aux", "the RI fitting basis is the top-level `auxbasis`, as for RI-MP2"),
];

fn retired_setting(block: &str, setting: &str) -> Option<&'static str> {
    RETIRED_SETTINGS
        .iter()
        .find(|(name, retired, _)| *name == block && *retired == setting)
        .map(|(_, _, replacement)| *replacement)
}


/// Top-level aliases that named a setting of several families at once, and
/// what replaces each.
const RETIRED_BLOCKS: &[(&str, &str)] = &[];
const RETIRED: &[(&str, &str)] = &[
    ("nroots", "the root count is `roots` in @tddft, @bse or @stda"),
    ("chemical_labels", "the transition labels are `chemical_labels` in @bse or @stda"),
    ("uccsd_reference", "the reference is on the method line, `method = UHF CCSD(T)` or `method = ROHF CCSD(T)`"),
];

fn is_known(key: &str) -> bool {
    super::input::GLOBAL_KEYWORDS.contains(&key) || super::casscf::is_input_keyword(key)
}

/// The block a top-level internal name belongs to.
fn home_block(key: &str) -> Option<&'static MethodBlock> {
    BLOCKS
        .iter()
        .find(|block| block.bare.contains(&key) || block.prefixes.iter().any(|prefix| key.starts_with(prefix)))
}

/// The internal name of `setting` in `block`, or `None` when it has none.
fn resolve(block: &MethodBlock, setting: &str) -> Option<String> {
    let owned = block.bare.contains(&setting) || block.prefixes.iter().any(|prefix| setting.starts_with(prefix));
    if owned && is_known(setting) {
        return Some(setting.to_string());
    }
    block.prefixes.iter().map(|prefix| format!("{prefix}{setting}")).find(|key| is_known(key))
}

/// The block-local spelling of an internal name: its prefix removed.
fn block_spelling<'a>(block: &MethodBlock, key: &'a str) -> &'a str {
    block.prefixes.iter().find_map(|prefix| key.strip_prefix(prefix)).unwrap_or(key)
}

/// Expands the method blocks of `input` into internal keyword names and
/// removes them from its sections; refuses those names at top level.
pub(super) fn expand_method_blocks(input: &mut BehemothInput) -> Result<()> {
    for (name, replacement) in RETIRED_BLOCKS {
        if input.sections.contains_key(*name) {
            bail!("the @{name} block is retired: {replacement}");
        }
    }
    for (key, replacement) in RETIRED {
        if input.value(key).is_some() {
            bail!("`{key}` is retired: {replacement}");
        }
    }
    for (key, value) in &input.values {
        if let Some(block) = home_block(key) {
            if let Some(replacement) = retired_setting(block.name, block_spelling(block, key)) {
                bail!("`{key}` is retired: {replacement}");
            }
            bail!(
                "`{key}` is a setting of the @{name} block ({methods}); write\n  @{name}\n    {setting} = {value}\n  end",
                name = block.name,
                methods = block.methods,
                setting = block_spelling(block, key),
            );
        }
    }
    let mut origin: Vec<(String, &'static str)> = Vec::new();
    for block in BLOCKS {
        let Some(section) = input.sections.remove(block.name) else {
            continue;
        };
        for (setting, value) in section.entries {
            if let Some(replacement) = retired_setting(block.name, &setting) {
                bail!("`{setting}` in @{} is retired: {replacement}", block.name);
            }
            let Some(key) = resolve(block, &setting) else {
                let elsewhere: Vec<String> = BLOCKS
                    .iter()
                    .filter(|other| other.name != block.name && resolve(other, &setting).is_some())
                    .map(|other| format!("@{}", other.name))
                    .collect();
                if elsewhere.is_empty() {
                    bail!("unknown setting `{setting}` in @{} ({})", block.name, block.methods);
                }
                bail!("`{setting}` is not a setting of @{}; it belongs in {}", block.name, elsewhere.join(" or "));
            };
            if let Some(previous) = input.values.get(&key) {
                let (_, other) = origin.iter().find(|(name, _)| *name == key).expect("expanded key has an origin");
                if previous.trim() != value.trim() {
                    bail!(
                        "`{setting}` is set to `{previous}` in @{other} and to `{value}` in @{}; the two blocks share this setting, so give it once",
                        block.name
                    );
                }
                continue;
            }
            origin.push((key.clone(), block.name));
            input.values.insert(key, value);
        }
    }
    Ok(())
}
