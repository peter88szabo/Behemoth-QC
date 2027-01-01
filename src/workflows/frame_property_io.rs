//! Validated, human-readable property records for ensemble restarts.
//! The checksum covers the model and the complete printed data. Decimal
//! values use the shortest round-trip exponent representation, so a resumed
//! frame is numerically identical to its in-memory original.

use super::{frame_path, FrameProperties, FrameProperty};
use crate::workflows::frame_identity::FrameIdentity;
use crate::workflows::spectra_checkpoint::atomic_write;
use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs;

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Identity {
    reference: Option<[u8; 32]>,
    index: usize,
    step: Option<usize>,
    elements: Vec<String>,
    requested: [bool; 4],
}

/// Property order is immaterial. A subset, a different geometry or a
/// different electronic reference is a different restart request.
fn identity(frame: &FrameIdentity, elements: &[String], requested: &[FrameProperty]) -> Identity {
    Identity {
        reference: Some(frame.reference),
        index: frame.index,
        step: frame.step,
        elements: elements.to_vec(),
        requested: FrameProperty::all().map(|p| requested.contains(&p)),
    }
}

/// Validate all parallel atom lists before indexing, including both halves
/// of the charge and TS records. Empty Mayer lists are measured zeroes.
/// An absent list means the bond observable was never evaluated.
pub(super) fn validate(p: &FrameProperties, n: usize) -> Result<[bool; 4]> {
    ensure!(
        n > 0 && p.ground_state_energy.is_finite(),
        "missing atoms or non-finite frame energy"
    );
    if let Some(d) = p.dipole_debye {
        ensure!(
            d.iter().all(|x| x.is_finite()) && d[3] >= 0.0,
            "invalid frame dipole"
        );
    }
    ensure!(
        p.polarizability_bohr3.is_some() == p.atomic_polarizability.is_some()
            && p.polarizability_bohr3.is_some() == p.c6.is_some()
            && p.polarizability_bohr3.is_none_or(f64::is_finite),
        "incomplete or non-finite polarizability record"
    );
    ensure!(
        p.mulliken_charges.is_some() == p.lowdin_charges.is_some(),
        "incomplete charge record"
    );
    for values in [
        &p.atomic_polarizability,
        &p.c6,
        &p.mulliken_charges,
        &p.lowdin_charges,
    ]
    .into_iter()
    .flatten()
    {
        ensure!(
            values.len() == n && values.iter().all(|x| x.is_finite()),
            "invalid atomic data for {n} QM atoms"
        );
    }
    if let Some(bonds) = &p.bond_orders {
        let mut seen = HashSet::new();
        for &(i, j, x) in bonds {
            ensure!(
                i < j && j < n && x.is_finite() && seen.insert((i, j)),
                "invalid or duplicate Mayer pair in property frame"
            );
        }
    }
    Ok([
        p.dipole_debye.is_some(),
        p.polarizability_bohr3.is_some(),
        p.bond_orders.is_some(),
        p.mulliken_charges.is_some(),
    ])
}

/// Keep the original table labels for plotting. The metadata and checksums
/// are comment lines, independent of the unit-bearing data columns.
fn payload(p: &FrameProperties, key: &Identity) -> Result<String> {
    ensure!(
        p.step == key.step && validate(p, key.elements.len())? == key.requested,
        "property fields or step do not match the frame request"
    );
    ensure!(
        key.elements
            .iter()
            .all(|e| !e.is_empty() && !e.chars().any(char::is_whitespace)),
        "invalid element label"
    );
    let mut text = format!(
        "# identity {}\n# frame step {}\n# ground-state energy {:e} Eh\n",
        serde_json::to_string(key)?,
        p.step.map_or_else(|| "unknown".into(), |s| s.to_string()),
        p.ground_state_energy
    );
    if let Some([x, y, z, m]) = p.dipole_debye {
        text.push_str(&format!(
            "dipole_debye  {x:e} {y:e} {z:e}  magnitude {m:e}\n"
        ));
    }
    if let (Some(alpha), Some(values), Some(c6)) =
        (p.polarizability_bohr3, &p.atomic_polarizability, &p.c6)
    {
        text.push_str(&format!(
            "polarizability_bohr3  {alpha:e}\n# atom  element  alpha_A/bohr^3  C6_AA\n"
        ));
        for (i, e) in key.elements.iter().enumerate() {
            text.push_str(&format!(
                "atom {:>4} {e:>3} {:e} {:e}\n",
                i + 1,
                values[i],
                c6[i]
            ));
        }
    }
    if let (Some(m), Some(l)) = (&p.mulliken_charges, &p.lowdin_charges) {
        text.push_str("# atom  element  mulliken  lowdin\n");
        for (i, e) in key.elements.iter().enumerate() {
            text.push_str(&format!(
                "charge {:>4} {e:>3} {:e} {:e}\n",
                i + 1,
                m[i],
                l[i]
            ));
        }
    }
    if let Some(bonds) = &p.bond_orders {
        text.push_str("# i  j  mayer_bond_order\n");
        for &(i, j, v) in bonds {
            text.push_str(&format!("bond {:>4} {:>4} {v:e}\n", i + 1, j + 1));
        }
    }
    Ok(text)
}

fn save(dir: &str, p: &FrameProperties, key: Identity) -> Result<String> {
    let path = frame_path(dir, key.step, key.index);
    let data = payload(p, &key)?;
    let bytes = format!(
        "# behemoth-properties-v2 {:x}\n{data}",
        Sha256::digest(data.as_bytes())
    );
    atomic_write(&path, bytes.as_bytes())?;
    Ok(path)
}

/// Standalone property export. With no electronic identity this record can
/// be read and analyzed, but it can never constitute a workflow cache hit.
pub fn write_frame_properties(
    dir: &str,
    p: &FrameProperties,
    elements: &[String],
    index: usize,
) -> Result<String> {
    let requested = validate(p, elements.len())?;
    save(
        dir,
        p,
        Identity {
            reference: None,
            index,
            step: p.step,
            elements: elements.to_vec(),
            requested,
        },
    )
}

/// Publish only a complete result for this particular calculation.
pub fn checkpoint_properties(
    dir: &str,
    p: &FrameProperties,
    elements: &[String],
    frame: &FrameIdentity,
    wanted: &[FrameProperty],
) -> Result<String> {
    save(dir, p, identity(frame, elements, wanted))
}

/// Parse only complete canonical records. Checking against the re-encoded
/// body catches duplicates, malformed headings, changed atom labels, a
/// missing ground energy and any row omitted within an atomic array.
fn load(path: &str) -> Result<(Identity, FrameProperties)> {
    let text = fs::read_to_string(path).with_context(|| format!("reading property file {path}"))?;
    let (header, data) = text
        .split_once('\n')
        .context("empty or incomplete frame property file")?;
    ensure!(
        header
            == format!(
                "# behemoth-properties-v2 {:x}",
                Sha256::digest(data.as_bytes())
            ),
        "legacy property file or failed checksum"
    );
    let mut lines = data.lines();
    let key: Identity = serde_json::from_str(
        lines
            .next()
            .and_then(|l| l.strip_prefix("# identity "))
            .context("missing frame identity")?,
    )?;
    let mut p = FrameProperties {
        step: key.step,
        ground_state_energy: f64::NAN,
        ..Default::default()
    };
    for line in lines {
        let fields: Vec<_> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["#", "ground-state", "energy", e, "Eh"] => p.ground_state_energy = e.parse()?,
            ["#", "i", "j", "mayer_bond_order"] => p.bond_orders = Some(Vec::new()),
            ["#", ..] => {}
            ["dipole_debye", x, y, z, "magnitude", m] => {
                p.dipole_debye = Some([x.parse()?, y.parse()?, z.parse()?, m.parse()?])
            }
            ["polarizability_bohr3", v] => p.polarizability_bohr3 = Some(v.parse()?),
            ["atom", _, _, x, y] => {
                p.atomic_polarizability
                    .get_or_insert_with(Vec::new)
                    .push(x.parse()?);
                p.c6.get_or_insert_with(Vec::new).push(y.parse()?);
            }
            ["charge", _, _, x, y] => {
                p.mulliken_charges
                    .get_or_insert_with(Vec::new)
                    .push(x.parse()?);
                p.lowdin_charges
                    .get_or_insert_with(Vec::new)
                    .push(y.parse()?);
            }
            ["bond", a, b, x] => {
                let one_based = |v: &str| {
                    v.parse::<usize>()?
                        .checked_sub(1)
                        .context("zero atom index in Mayer record")
                };
                p.bond_orders
                    .as_mut()
                    .context("missing bond header")?
                    .push((one_based(a)?, one_based(b)?, x.parse()?));
            }
            _ => bail!("malformed property row in {path}"),
        }
    }
    ensure!(
        data == payload(&p, &key)?,
        "inconsistent frame property labels, rows or units"
    );
    Ok((key, p))
}

/// Check integrity before returning a standalone record. Resuming a specific
/// calculation additionally requires the identity check in `resume_properties`.
pub fn read_frame_properties(path: &str) -> Result<FrameProperties> {
    Ok(load(path)?.1)
}

/// A missing, old, partial or incompatible record is a cache miss. The
/// workflow evaluates it again and publishes a new complete record.
pub fn resume_properties(
    path: &str,
    frame: &FrameIdentity,
    elements: &[String],
    wanted: &[FrameProperty],
) -> Option<FrameProperties> {
    match load(path) {
        Ok((key, properties)) if key == identity(frame, elements, wanted) => Some(properties),
        Ok(_) => None,
        Err(e) => {
            if std::path::Path::new(path).exists() {
                eprintln!("Recomputing properties for {path} ({e:#})");
            }
            None
        }
    }
}

#[cfg(test)]
#[path = "frame_property_io_tests.rs"]
mod tests;
