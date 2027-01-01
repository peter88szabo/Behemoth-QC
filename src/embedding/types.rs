use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};

use crate::utils::xyzparser::{XYZ_ANGSTROM_TO_BOHR, XYZ_BOHR_TO_ANGSTROM};

/// Coordinate conversion for writing sites beside Behemoth XYZ geometries.
/// This is the reciprocal of the historical XYZ factor, so using this value
/// for a charge file and reading it again recovers the original bohr sites
/// within floating-point roundoff.
pub const BOHR_TO_ANGSTROM: f64 = XYZ_BOHR_TO_ANGSTROM;

/// Units at the input boundary. Stored coordinates always use bohr.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LengthUnit {
    Bohr,
    Angstrom,
}

/// An immutable external site; charge is in units of the positive elementary charge.
/// Signed and zero charges are allowed. This site has no basis or electrons.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointCharge {
    charge: f64,
    position_bohr: [f64; 3],
}

impl PointCharge {
    /// Store the site in bohr. Angstrom input follows the same conversion
    /// as the QM coordinates. Coordinates already in bohr are unchanged.
    pub fn new(charge: f64, position: [f64; 3], unit: LengthUnit) -> Result<Self> {
        ensure!(charge.is_finite(), "external charge must be finite");
        let scale = match unit {
            LengthUnit::Bohr => 1.0,
            LengthUnit::Angstrom => XYZ_ANGSTROM_TO_BOHR,
        };
        let position_bohr = position.map(|value| value * scale);
        ensure!(
            position_bohr.iter().all(|value| value.is_finite()),
            "external charge coordinates must be finite in bohr"
        );
        Ok(Self {
            charge,
            position_bohr,
        })
    }

    pub fn charge(&self) -> f64 {
        self.charge
    }

    pub fn position_bohr(&self) -> [f64; 3] {
        self.position_bohr
    }
}

/// A fixed external environment. Site order is preserved in returned gradients.
/// Coincident MM sites are allowed because this layer contains no MM-MM energy.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PointChargeEnvironment {
    charges: Vec<PointCharge>,
}

impl PointChargeEnvironment {
    pub fn new(charges: Vec<PointCharge>) -> Self {
        Self { charges }
    }

    pub fn charges(&self) -> &[PointCharge] {
        &self.charges
    }

    /// Reads a count followed by exactly `count` rows of `q x y z`.
    /// Blank lines and `#` comments are accepted; units must be explicit.
    /// Extra columns (including xTB hardness) and extra rows are rejected.
    pub fn from_text(text: &str, unit: LengthUnit) -> Result<Self> {
        let mut lines = text.lines().enumerate().filter_map(|(index, line)| {
            let data = line.split('#').next().unwrap_or("").trim();
            (!data.is_empty()).then_some((index + 1, data))
        });
        let (_, header) = lines
            .next()
            .ok_or_else(|| anyhow!("empty point-charge input"))?;
        ensure!(
            header.split_whitespace().count() == 1,
            "expected a single point-charge count"
        );
        let count = header
            .parse::<usize>()
            .context("invalid point-charge count")?;
        // Do not allocate based on an untrusted count before reading any data.
        let mut charges = Vec::new();
        for site in 0..count {
            let (number, line) = lines.next().ok_or_else(|| {
                anyhow!(
                    "point-charge input ended before site {} of {count}",
                    site + 1
                )
            })?;
            let columns = line.split_whitespace().collect::<Vec<_>>();
            ensure!(
                columns.len() == 4,
                "point-charge line {number}: expected exactly q x y z (no hardness column)"
            );
            let values = columns
                .iter()
                .map(|value| {
                    value
                        .parse::<f64>()
                        .with_context(|| format!("invalid number on point-charge line {number}"))
                })
                .collect::<Result<Vec<_>>>()?;
            charges.push(
                PointCharge::new(values[0], [values[1], values[2], values[3]], unit)
                    .with_context(|| format!("invalid point-charge line {number}"))?,
            );
        }
        if let Some((number, _)) = lines.next() {
            bail!("unexpected data after {count} point charges on line {number}");
        }
        Ok(Self::new(charges))
    }

    pub fn from_file(path: impl AsRef<Path>, unit: LengthUnit) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("could not read point-charge file {}", path.display()))?;
        Self::from_text(&text, unit)
            .with_context(|| format!("invalid point-charge file {}", path.display()))
    }
}
