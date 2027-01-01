//! Reader for externally supplied species recipes.
//!
//! Numeric-atom-centered-orbital codes distribute their element definitions as
//! *recipes*: a confinement specification, the occupied valence shells, and a
//! list of additional functions to append. The final radial functions are not
//! in the file -- they are whatever the reading code's own atomic solver
//! produces from those instructions.
//!
//! This reader parses that documented syntax and hands the instructions to
//! [`super::tier_basis`], which realizes them with Behemoth's own solvers. No
//! external file is vendored here: the caller supplies a path at run time, the
//! parsed parameters stay in memory, and nothing in the library's own test
//! suite depends on such a file being present.
//!
//! Recognized directives (others are ignored):
//!
//! ```text
//! species        <symbol>
//! nucleus        <Z>
//! cut_pot        <onset> <width> <scale>
//! valence        <n> <l> <occupation>
//! ion_occ        <n> <l> <occupation>
//! hydro          <n> <l> <effective charge>
//! ```

use std::path::Path;

use anyhow::{bail, Context, Result};

use super::tier_basis::HydrogenicShell;

/// One element's parsed recipe.
#[derive(Clone, Debug, Default)]
pub struct SpeciesRecipe {
    pub symbol: String,
    pub atomic_number: u32,
    /// `(onset, width, scale)` of the cutoff potential, if given.
    pub cutoff_potential: Option<(f64, f64, f64)>,
    /// Hydrogenic additions, in file order.
    pub hydrogenic: Vec<HydrogenicShell>,
    /// `(n, l, occupation)` valence shells, for reference.
    pub valence: Vec<(usize, usize, f64)>,
}

impl SpeciesRecipe {
    /// Confinement cutoff implied by `cut_pot`.
    ///
    /// The external form is an onset plus a width over which the wall rises;
    /// Behemoth's smooth wall is parameterized by an inner radius and the
    /// radius at which it diverges, so onset maps to the inner radius and
    /// `onset + width` to the divergence. The two functional forms are not
    /// identical, so a basis built this way is of comparable quality to the
    /// original rather than a reproduction of it.
    pub fn confinement_radii(&self) -> Option<(f64, f64)> {
        self.cutoff_potential
            .map(|(onset, width, _)| (onset, onset + width))
    }
}

/// Parses every species block in a recipe file.
pub fn read_species_file(path: impl AsRef<Path>) -> Result<Vec<SpeciesRecipe>> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading species recipe {}", path.display()))?;
    parse_species_text(&text)
}

/// Parses recipe text that may contain several species blocks.
pub fn parse_species_text(text: &str) -> Result<Vec<SpeciesRecipe>> {
    let mut recipes: Vec<SpeciesRecipe> = Vec::new();
    for raw in text.lines() {
        // Comments run to end of line and blank lines are ignored.
        let line = match raw.find('#') {
            Some(position) => &raw[..position],
            None => raw,
        };
        let mut fields = line.split_whitespace();
        let Some(directive) = fields.next() else {
            continue;
        };
        match directive {
            "species" => {
                let symbol = fields
                    .next()
                    .context("`species` needs a chemical symbol")?
                    .to_string();
                recipes.push(SpeciesRecipe {
                    symbol,
                    ..SpeciesRecipe::default()
                });
            }
            "nucleus" => {
                let current = recipes
                    .last_mut()
                    .context("`nucleus` appeared before any `species`")?;
                let value: f64 = parse_number(fields.next(), "nucleus")?;
                current.atomic_number = value.round() as u32;
            }
            "cut_pot" => {
                let current = recipes
                    .last_mut()
                    .context("`cut_pot` appeared before any `species`")?;
                let onset = parse_number(fields.next(), "cut_pot onset")?;
                let width = parse_number(fields.next(), "cut_pot width")?;
                let scale = parse_number(fields.next(), "cut_pot scale")?;
                current.cutoff_potential = Some((onset, width, scale));
            }
            "valence" => {
                let current = recipes
                    .last_mut()
                    .context("`valence` appeared before any `species`")?;
                let principal = parse_number(fields.next(), "valence n")?.round() as usize;
                let angular = parse_angular(fields.next(), "valence l")?;
                let occupation = parse_number(fields.next(), "valence occupation")?;
                current.valence.push((principal, angular, occupation));
            }
            "hydro" => {
                let current = recipes
                    .last_mut()
                    .context("`hydro` appeared before any `species`")?;
                let principal = parse_number(fields.next(), "hydro n")?.round() as usize;
                let angular = parse_angular(fields.next(), "hydro l")?;
                let charge = parse_number(fields.next(), "hydro effective charge")?;
                if principal <= angular {
                    bail!("hydro {principal} {angular} is impossible: n must exceed l");
                }
                current.hydrogenic.push(HydrogenicShell {
                    principal,
                    angular_momentum: angular,
                    effective_charge: charge,
                });
            }
            // `ion_occ`, grid directives, masses and the rest describe steps
            // this reader does not perform; ignoring them is deliberate rather
            // than an omission, because silently mis-realizing them would be
            // worse than not offering them.
            _ => {}
        }
    }
    if recipes.is_empty() {
        bail!("no `species` block found");
    }
    Ok(recipes)
}

fn parse_number(field: Option<&str>, what: &str) -> Result<f64> {
    let text = field.with_context(|| format!("`{what}` is missing a value"))?;
    // Trailing periods are common in occupation columns.
    let cleaned = text.trim_end_matches('.');
    let cleaned = if cleaned.is_empty() { "0" } else { cleaned };
    cleaned
        .parse::<f64>()
        .with_context(|| format!("`{what}` is not a number: {text}"))
}

fn parse_angular(field: Option<&str>, what: &str) -> Result<usize> {
    let text = field.with_context(|| format!("`{what}` is missing a value"))?;
    match text.trim().to_ascii_lowercase().as_str() {
        "s" => Ok(0),
        "p" => Ok(1),
        "d" => Ok(2),
        "f" => Ok(3),
        "g" => Ok(4),
        "h" => Ok(5),
        other => other
            .parse::<usize>()
            .with_context(|| format!("`{what}` is not an angular momentum: {text}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deliberately inline text, not a file on disk: the library's own tests
    /// must not require any external species definition to be installed.
    const SAMPLE: &str = "\
  species        O
    nucleus             8
    mass                15.9994
    l_hartree           4
    cut_pot             3.5  1.5  1.0
    radial_base         36 5.0
     angular_grids specified
      division   0.2659   50
      outer_grid 302
    valence      2  s   2.
    valence      2  p   4.
    ion_occ      2  s   1.
     hydro 2 p 1.8
     hydro 3 d 7.6
     hydro 3 s 6.4   # trailing comment
";

    #[test]
    fn parses_a_species_block() {
        let recipes = parse_species_text(SAMPLE).unwrap();
        assert_eq!(recipes.len(), 1);
        let oxygen = &recipes[0];
        assert_eq!(oxygen.symbol, "O");
        assert_eq!(oxygen.atomic_number, 8);
        assert_eq!(oxygen.cutoff_potential, Some((3.5, 1.5, 1.0)));
        assert_eq!(oxygen.confinement_radii(), Some((3.5, 5.0)));
        assert_eq!(oxygen.valence, vec![(2usize, 0usize, 2.0), (2, 1, 4.0)]);
        assert_eq!(oxygen.hydrogenic.len(), 3);
        assert_eq!(
            oxygen.hydrogenic[1],
            HydrogenicShell {
                principal: 3,
                angular_momentum: 2,
                effective_charge: 7.6
            }
        );
    }

    #[test]
    fn rejects_an_impossible_hydrogenic_shell() {
        let error = parse_species_text("species X\nnucleus 1\nhydro 2 d 1.0\n")
            .expect_err("n must exceed l");
        assert!(error.to_string().contains("n must exceed l"));
    }

    #[test]
    fn refuses_text_with_no_species_block() {
        assert!(parse_species_text("nucleus 8\n").is_err());
    }
}
