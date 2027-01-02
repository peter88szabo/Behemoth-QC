//! Correlation methods that are driver methods of their own: MP2, coupled
//! cluster and pCCD. They follow a Hartree-Fock reference on the method line and
//! replace its driver method:
//!
//! ```text
//! method = HF MP2       method = HF RI-MP2        method = UHF MP2
//! method = HF EOM-CCSD  method = HF EOM-CCSD*
//! method = HF CC2       method = HF RI-CC2
//! method = HF ADC(2)    method = HF RI-SCS-ADC(2)
//! method = HF CCSD(T)   method = HF RI-CCSD(T)    method = HF CD-CCSD(T)
//! method = UHF RI-CCSD  method = ROHF-RIJK RI-CCSD(T)
//! method = HF pCCD      method = HF-RIJK pCCD     (fitted from the RI-JK reference)
//! ```
//!
//! `RI-` names density-fitted correlation integrals; their fitting basis is
//! the top-level `auxbasis`, for RI-MP2 and RI-CCSD alike. `CD-` names
//! Cholesky vectors, whose threshold is `@ccsd cholesky_threshold`.

use anyhow::{bail, Result};
use behemoth::correlation::adc2::Adc2Scaling;

use super::MethodChoice;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CorrelationIntegrals {
    Exact,
    Ri,
    Cholesky,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CorrelationLevel {
    Mp2,
    Cc2,
    Adc2(Adc2Scaling),
    EomCcsd,
    EomCcsdStar,
    Ccsd,
    CcsdT,
    Pccd,
    Unoslgpt2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct DriverCorrelation {
    pub(super) level: CorrelationLevel,
    pub(super) integrals: CorrelationIntegrals,
    /// Spelled `UMP2`/`UCCSD...`: valid only on a UHF or ROHF reference.
    pub(super) unrestricted: bool,
}

impl DriverCorrelation {
    /// The method-line spelling, e.g. `RI-CCSD(T)`.
    pub(super) fn name(self) -> String {
        let prefix = match self.integrals {
            CorrelationIntegrals::Exact => "",
            CorrelationIntegrals::Ri => "RI-",
            CorrelationIntegrals::Cholesky => "CD-",
        };
        let level = match self.level {
            CorrelationLevel::Mp2 => "MP2",
            CorrelationLevel::Cc2 => "CC2",
            CorrelationLevel::Adc2(scaling) => scaling.name(false),
            CorrelationLevel::EomCcsd => "EOM-CCSD",
            CorrelationLevel::EomCcsdStar => "EOM-CCSD*",
            CorrelationLevel::Ccsd => "CCSD",
            CorrelationLevel::CcsdT => "CCSD(T)",
            CorrelationLevel::Pccd => "pCCD",
            CorrelationLevel::Unoslgpt2 => "UNOSLGPT2",
        };
        format!("{prefix}{level}")
    }
}

/// Exact and fitted neutral ADC(2) labels shared by input and CLI.
/// Accept both common placements of RI relative to SCS/SOS. Keep
/// explicit orders such as ADC(2)-x or ADC(3) outside this mapping.
pub(super) fn adc2_method(task: &str) -> Option<MethodChoice> {
    use Adc2Scaling::{Scs, Sos, Standard};
    let label = task.to_ascii_lowercase().replace('_', "-");
    let label = label.strip_suffix("(2)").map(|s| format!("{s}2")).unwrap_or(label);
    let (scaling, ri) = match label.as_str() {
        "adc2" => (Standard, false),
        "ri-adc2" | "riadc2" => (Standard, true),
        "scs-adc2" | "scsadc2" => (Scs, false),
        "ri-scs-adc2" | "scs-ri-adc2" | "riscsadc2" => (Scs, true),
        "sos-adc2" | "sosadc2" => (Sos, false),
        "ri-sos-adc2" | "sos-ri-adc2" | "risosadc2" => (Sos, true),
        _ => return None,
    };
    Some(MethodChoice::Adc2 { scaling, ri })
}

/// The driver correlation method named by `task`, or `None`.
pub(super) fn driver_correlation(task: &str) -> Option<DriverCorrelation> {
    use CorrelationIntegrals::*;
    use CorrelationLevel::*;
    if let Some(MethodChoice::Adc2 { scaling, ri }) = adc2_method(task) {
        return Some(DriverCorrelation {
            level: Adc2(scaling),
            integrals: if ri { Ri } else { Exact },
            unrestricted: false,
        });
    }
    let lower = task.to_ascii_lowercase();
    let (integrals, rest) = if let Some(rest) = lower.strip_prefix("ri-").or_else(|| lower.strip_prefix("ri_")) {
        (Ri, rest)
    } else if let Some(rest) = lower.strip_prefix("cd-").or_else(|| lower.strip_prefix("cd_")) {
        (Cholesky, rest)
    } else if lower == "rimp2" {
        (Ri, "mp2")
    } else if lower == "ricc2" {
        (Ri, "cc2")
    } else if lower == "riump2" {
        (Ri, "ump2")
    } else {
        (Exact, lower.as_str())
    };
    // Not normalised: `CCSDT` (full triples) must not read as CCSD(T).
    let (level, unrestricted) = match rest {
        "mp2" => (Mp2, false),
        "ump2" | "u-mp2" | "u_mp2" => (Mp2, true),
        "cc2" => (Cc2, false),
        "eom-ccsd" | "eom_ccsd" | "eomccsd" | "eom-ee-ccsd" | "eomee-ccsd" => (EomCcsd, false),
        "eom-ccsd*" | "eom_ccsd*" | "eomccsd*" | "eom-ee-ccsd*" | "eomee-ccsd*" | "eom-ccsd-star" => (EomCcsdStar, false),
        "ccsd" | "rccsd" => (Ccsd, false),
        "ccsd(t)" | "ccsd_t" | "ccsd-t" | "rccsd(t)" => (CcsdT, false),
        "uccsd" => (Ccsd, true),
        "uccsd(t)" | "uccsd_t" | "uccsd-t" => (CcsdT, true),
        "pccd" | "oo-pccd" | "oo_pccd" | "oopccd" | "ap1rog" => (Pccd, false),
        "unoslgpt2" | "unoslgpt" | "uno-slgpt2" => (Unoslgpt2, true),
        _ => return None,
    };
    Some(DriverCorrelation { level, integrals, unrestricted })
}

/// The driver method of `correlation` on the reference token `reference`
/// (without its backend; `rijk` when it has one), its CLI name and the extra
/// CLI flags it needs.
pub(super) fn driver_correlation_method(
    reference: &str,
    rijk: bool,
    correlation: DriverCorrelation,
    explicitly_unfitted_cc: bool,
) -> Result<(MethodChoice, &'static str, Vec<String>)> {
    let name = correlation.name();
    let determinant = match reference.to_ascii_lowercase().as_str() {
        "hf" | "rhf" => None,
        "uhf" => Some("uhf"),
        "rohf" => Some("rohf"),
        other => bail!("{name} needs a Hartree-Fock reference (HF, UHF or ROHF), not `{other}`"),
    };
    if correlation.unrestricted && determinant.is_none() {
        bail!(
            "U{name} runs on a UHF or ROHF reference: `method = UHF {name}`; closed-shell {name} on RHF is \
             `method = HF {name}`"
        );
    }
    let mut flags = Vec::new();
    if matches!(correlation.level, CorrelationLevel::EomCcsd | CorrelationLevel::EomCcsdStar) {
        if determinant.is_some() || rijk {
            bail!("{name} needs a closed-shell HF reference with exact Coulomb and exchange");
        }
        if correlation.integrals == CorrelationIntegrals::Cholesky {
            bail!("CD-EOM-CCSD is unavailable. Use EOM-CCSD or RI-EOM-CCSD");
        }
        if correlation.integrals == CorrelationIntegrals::Ri {
            if correlation.level == CorrelationLevel::EomCcsdStar {
                bail!("EOM-CCSD* requires exact correlation integrals");
            }
            return Ok((MethodChoice::RiEomCcsd, "ri-eom-ccsd", flags));
        }
        return if correlation.level == CorrelationLevel::EomCcsdStar {
            Ok((MethodChoice::EomCcsdStar, "eom-ccsd*", flags))
        } else {
            Ok((MethodChoice::EomCcsd, "eom-ccsd", flags))
        };
    }
    if let CorrelationLevel::Adc2(scaling) = correlation.level {
        if determinant.is_some() || rijk || correlation.integrals == CorrelationIntegrals::Cholesky {
            bail!("{name} needs a conventional closed-shell HF reference and exact or RI correlation");
        }
        let method = MethodChoice::Adc2 { scaling, ri: correlation.integrals == CorrelationIntegrals::Ri };
        return Ok((method, method.name(), flags));
    }
    if correlation.level == CorrelationLevel::Cc2 {
        if determinant.is_some() || rijk {
            bail!("{name} needs a conventional closed-shell HF reference");
        }
        return match correlation.integrals {
            CorrelationIntegrals::Exact => Ok((MethodChoice::Cc2, "cc2", flags)),
            CorrelationIntegrals::Ri => Ok((MethodChoice::RiCc2, "ri-cc2", flags)),
            CorrelationIntegrals::Cholesky => bail!("CD-CC2 is unavailable. Use CC2 or RI-CC2"),
        };
    }
    if correlation.level == CorrelationLevel::Unoslgpt2 {
        if correlation.integrals != CorrelationIntegrals::Exact {
            bail!(
                "{name} is not available: UNOSLGPT2 takes its integrals from `@unoslgpt integrals = cholesky|ri` \
                 (with `@unoslgpt aux` for RI); write `method = UHF UNOSLGPT2`"
            );
        }
        if determinant != Some("uhf") {
            bail!("UNOSLGPT2 is built on an M_S = 0 UHF determinant: `method = UHF UNOSLGPT2` with multi = 1");
        }
        return Ok((MethodChoice::Unoslgpt2, "unoslgpt2", flags));
    }
    if correlation.level == CorrelationLevel::Pccd {
        // pCCD is fitted when the reference is (`HF-RIJK pCCD`, basis in
        // `@pccd aux`); there is no RI-/CD-pCCD of its own.
        if correlation.integrals != CorrelationIntegrals::Exact {
            bail!("{name} is not available: pCCD is fitted on an RI-JK reference, `method = HF-RIJK pCCD`");
        }
        if determinant.is_some() {
            bail!("pCCD is closed-shell only: `method = HF pCCD` (or HF-RIJK pCCD) on an RHF reference");
        }
        return Ok((MethodChoice::Pccd, "pccd", flags));
    }
    if correlation.level == CorrelationLevel::Mp2 {
        return match (determinant, correlation.integrals) {
            (_, CorrelationIntegrals::Cholesky) => bail!("CD-MP2 is not available; use MP2 or RI-MP2"),
            (None, CorrelationIntegrals::Exact) => Ok((MethodChoice::Mp2, "mp2", flags)),
            (None, CorrelationIntegrals::Ri) => Ok((MethodChoice::RiMp2, "ri-mp2", flags)),
            (Some("uhf"), CorrelationIntegrals::Exact) => Ok((MethodChoice::Ump2, "ump2", flags)),
            (Some("uhf"), CorrelationIntegrals::Ri) => Ok((MethodChoice::RiUmp2, "ri-ump2", flags)),
            (Some(_), _) => bail!("ROHF-MP2 is not available; use `method = UHF MP2`"),
        };
    }
    match correlation.integrals {
        // The method line explicitly names the correlation integrals.
        // Preserve the bare CLI default (RI correlation on a fitted HF).
        // An explicit choice of conventional CC on fitted orbitals must
        // override the fitted-reference CLI default. Restricted CC rebuilds
        // the packed integrals under its memory guard. Open-shell CC obtains
        // its usual tight (1e-10 Eh) Cholesky factors directly from the AOs.
        CorrelationIntegrals::Exact if rijk && (explicitly_unfitted_cc
            || (determinant.is_none() && correlation.level == CorrelationLevel::Ccsd)) => {
            flags.extend(["--ccsd-integrals".to_string(), "exact".to_string()]);
        }
        CorrelationIntegrals::Exact if rijk => bail!(
            "an RI-JK reference keeps no four-index integrals, so plain {name} cannot run on it; write \
             `method = {}-RIJK RI-{name}` (fitting basis from `auxbasis`) or `CD-{name}`",
            reference.to_ascii_uppercase()
        ),
        CorrelationIntegrals::Exact => {}
        CorrelationIntegrals::Ri => flags.extend(["--ccsd-integrals".to_string(), "ri".to_string()]),
        CorrelationIntegrals::Cholesky => flags.extend(["--ccsd-integrals".to_string(), "cholesky".to_string()]),
    }
    let triples = correlation.level == CorrelationLevel::CcsdT;
    let (method, cli_name) = match (determinant, triples) {
        (None, false) => (MethodChoice::Ccsd, "ccsd"),
        (None, true) => (MethodChoice::CcsdT, "ccsd(t)"),
        (Some(_), false) => (MethodChoice::Uccsd, "uccsd"),
        (Some(_), true) => (MethodChoice::UccsdT, "uccsd(t)"),
    };
    if let Some(determinant) = determinant {
        flags.extend(["--uccsd-reference".to_string(), determinant.to_string()]);
    }
    Ok((method, cli_name, flags))
}

/// The method-line form of a driver correlation method written in place of
/// the reference (`method = RI-MP2`, `CCSD(T)-RIJK`, `ROHF-CCSD(T)`), or
/// `None`.
pub(super) fn driver_correlation_as_reference(base: &str, backend: Option<&str>) -> Option<String> {
    let lower = base.to_ascii_lowercase();
    let (reference, rest) = match (lower.strip_prefix("uhf-"), lower.strip_prefix("rohf-")) {
        (Some(rest), _) => ("UHF", rest),
        (_, Some(rest)) => ("ROHF", rest),
        _ => ("", lower.as_str()),
    };
    let correlation = driver_correlation(rest)?;
    let reference = match reference {
        "" if correlation.unrestricted => "UHF",
        "" => "HF",
        named => named,
    };
    // Keep the historical suggestion for the retired shorthand. Explicit
    // HF-RIJK CCSD can also rebuild four-centre integrals for correlation.
    let correlation = if backend.is_some()
        && correlation.integrals == CorrelationIntegrals::Exact
        && matches!(correlation.level, CorrelationLevel::Ccsd | CorrelationLevel::CcsdT)
    {
        DriverCorrelation { integrals: CorrelationIntegrals::Ri, ..correlation }
    } else {
        correlation
    };
    let backend = if backend.is_some() { "-RIJK" } else { "" };
    Some(format!("{reference}{backend} {}", correlation.name()))
}

impl DriverCorrelation {
    /// Select only the post-SCF pair integrals. Preserve the spin reference,
    /// triples suffix and ADC spin scaling. Explicit method prefixes are
    /// assertions, so a contradictory boolean is an input error.
    pub(super) fn select_ri(&mut self, block: &str, enabled: bool) -> Result<()> {
        use CorrelationLevel::*;
        let family = match self.level {
            Mp2 => "mp2",
            Cc2 => "cc2",
            Adc2(_) => "adc2",
            EomCcsd | EomCcsdStar => "eom",
            Ccsd | CcsdT => "ccsd",
            _ => bail!("@{block} ri_aux does not apply to {}", self.name()),
        };
        if family != block {
            bail!("@{block} ri_aux does not apply to {}. Use @{family}", self.name());
        }
        match (self.integrals, enabled) {
            (CorrelationIntegrals::Exact, true) => self.integrals = CorrelationIntegrals::Ri,
            (CorrelationIntegrals::Ri, false) | (CorrelationIntegrals::Cholesky, true) => {
                bail!("@{block} ri_aux = {enabled} conflicts with {}. Remove the integral prefix from the method line", self.name())
            }
            _ => {}
        }
        Ok(())
    }
}
