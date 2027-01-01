//! Parsing a `target:scheme` guess specification.
//!
//! Lives here rather than in the command-line layer because the syntax
//! describes this module's own types, and both the input file and the flag
//! parser want exactly the same answer from exactly the same text.

use super::{GuessTarget, Scheme};
use anyhow::{anyhow, Result};

/// Parses `target:scheme`, or a bare `scheme` which keeps `default_target`.
///
/// Examples: `orbitals:aspc`, `fock:pulay-6-2`, `density:niklasson-7`,
/// `aspc-8`, `none`.
pub fn parse_specification(text: &str, default_target: GuessTarget) -> Result<(GuessTarget, Scheme)> {
    let text = text.trim();
    let (target, scheme) = match text.split_once(':') {
        Some((target, scheme)) => {
            let parsed = GuessTarget::parse(target).ok_or_else(|| {
                anyhow!(
                    "unknown SCF guess target `{target}` in `{text}`; use density, fock or orbitals"
                )
            })?;
            (parsed, scheme)
        }
        None => (default_target, text),
    };
    let scheme = Scheme::parse(scheme)?;
    // Catch an impossible pairing here, where the user's own spelling is
    // still to hand, rather than at the first dynamics step.
    scheme.supports(target)?;
    Ok((target, scheme))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bare_scheme_keeps_the_default_target() {
        let (target, scheme) = parse_specification("aspc", GuessTarget::Orbitals).unwrap();
        assert_eq!(target, GuessTarget::Orbitals);
        assert_eq!(scheme, Scheme::Polynomial { points: 4, order: 1 });

        let (target, _) = parse_specification("previous", GuessTarget::Density).unwrap();
        assert_eq!(target, GuessTarget::Density);
    }

    #[test]
    fn a_qualified_specification_sets_both() {
        let (target, scheme) = parse_specification("fock:pulay-6-2", GuessTarget::Orbitals).unwrap();
        assert_eq!(target, GuessTarget::Fock);
        assert_eq!(scheme, Scheme::LeastSquares { points: 6, degree: 2 });

        let (target, scheme) =
            parse_specification("density:niklasson-7", GuessTarget::Orbitals).unwrap();
        assert_eq!(target, GuessTarget::Density);
        assert_eq!(scheme, Scheme::Niklasson { points: 7 });
    }

    /// An impossible pairing must be refused while the user's spelling is
    /// still available to quote back.
    #[test]
    fn an_impossible_pairing_is_refused_at_parse_time() {
        let error = parse_specification("orbitals:niklasson", GuessTarget::Orbitals)
            .expect_err("Niklasson cannot drive orbitals");
        assert!(error.to_string().contains("gauge"), "{error}");
    }

    #[test]
    fn bad_spellings_name_what_was_wrong() {
        let error = parse_specification("banana:aspc", GuessTarget::Orbitals).unwrap_err();
        assert!(error.to_string().contains("banana"), "{error}");
        let error = parse_specification("orbitals:banana", GuessTarget::Orbitals).unwrap_err();
        assert!(error.to_string().contains("banana"), "{error}");
    }
}
