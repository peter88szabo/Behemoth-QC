//! D4 reference-system data: per-element reference coordination numbers,
//! charges, and dynamic polarizabilities, extracted from dftd4's
//! `reference.f90`/`reference.inc`.
//!
//! Each element has a handful of "reference systems" (a bare atom, a
//! saturated hydride, an aromatic-like environment, ...), each carrying its
//! own coordination number and a raw 23-point dynamic polarizability curve
//! (one value per imaginary frequency, for the Casimir-Polder integration in
//! [`super::model`]). Before that curve can be used, dftd4 first applies a
//! "hydride correction": each reference is paired with a small secondary
//! reference molecule (H2, CH4, NH3, C6H6, ...) and a fraction of that
//! molecule's own polarizability, scaled by a charge-dependent `zeta`
//! factor, is subtracted off. This module does exactly that correction and
//! nothing else — the *second* charge scaling (against the atom's actual,
//! molecular EEQ charge) happens later in [`super::model::weight_references`].

use anyhow::{bail, Context, Result};
use serde::Deserialize;

use super::element_data::{effective_charge, hardness};
use super::model::zeta;

const REFERENCE_SOURCE: &str = include_str!("data/reference.json");
const SECONDARY_SOURCE: &str = include_str!("data/secondary_reference.json");

#[derive(Debug, Deserialize)]
struct ReferenceTable {
    number_of_references: Vec<usize>,
    reference_cn: Vec<Vec<f64>>,
    reference_cn_bucket: Vec<Vec<f64>>,
    reference_charge: Vec<Vec<f64>>,
    reference_secondary_charge: Vec<Vec<f64>>,
    reference_secondary_system: Vec<Vec<i64>>,
    hydride_count: Vec<Vec<f64>>,
    alpha_scale: Vec<Vec<f64>>,
    reference_alpha: Vec<Vec<Vec<f64>>>,
}

#[derive(Debug, Deserialize)]
struct SecondaryTable {
    #[allow(dead_code)]
    charge: Vec<f64>,
    scale: Vec<f64>,
    alpha: Vec<Vec<f64>>,
}

fn reference_table() -> Result<&'static ReferenceTable> {
    static PARSED: std::sync::OnceLock<Result<ReferenceTable, String>> = std::sync::OnceLock::new();
    PARSED
        .get_or_init(|| serde_json::from_str(REFERENCE_SOURCE).map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|error| anyhow::anyhow!("failed to load D4 reference data: {error}"))
}

fn secondary_table() -> Result<&'static SecondaryTable> {
    static PARSED: std::sync::OnceLock<Result<SecondaryTable, String>> = std::sync::OnceLock::new();
    PARSED
        .get_or_init(|| serde_json::from_str(SECONDARY_SOURCE).map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|error| anyhow::anyhow!("failed to load D4 secondary reference table: {error}"))
}

/// One reference system of one element, after the hydride correction (but
/// before charge-scaling against the actual molecular EEQ charge).
#[derive(Clone, Debug)]
pub(crate) struct ElementReference {
    /// Reference coordination number (`refcovcn`), used for Gaussian CN weighting.
    pub cn: f64,
    /// Reference EEQ charge (`clsq`), combined with `Zeff` before charge-scaling.
    pub charge: f64,
    /// Triangular multiplicity of the reference's rounded CN bucket, including
    /// the upstream extra count in bucket zero (`set_refgw` in dftd4).
    pub gaussian_weight_multiplicity: usize,
    /// Hydride-corrected, but not yet charge-scaled, dynamic polarizability
    /// at the 23 Casimir-Polder quadrature frequencies.
    pub alpha: [f64; 23],
}

/// Builds every reference system of element `z`, applying the secondary
/// (hydride) polarizability correction with charge-scaling parameters
/// `ga`/`gc`.
pub(crate) fn element_references(z: usize, ga: f64, gc: f64) -> Result<Vec<ElementReference>> {
    let table = reference_table()?;
    let secondary = secondary_table()?;
    if z == 0 || z > table.number_of_references.len() {
        bail!("no D4 reference data tabulated for element Z={z}");
    }
    let index = z - 1;
    let count = table.number_of_references[index];

    // dftd4's set_refgw initializes bucket zero with one extra count, counts
    // references in nint(refcn) buckets (capped at 19), then uses c*(c+1)/2
    // Gaussian terms. Using just c changes the CN interpolation, notably the
    // small bare-atom contribution to hydrogen in molecular environments.
    // This multiplicity is independent of the hydride subtraction below.
    let buckets: Vec<i64> = table.reference_cn_bucket[index]
        .iter()
        .map(|value| (value.round() as i64).min(19))
        .collect();
    let multiplicity_of = |bucket: i64| -> usize {
        let count = buckets.iter().filter(|&&b| b == bucket).count() + usize::from(bucket == 0);
        count * (count + 1) / 2
    };

    let mut references = Vec::with_capacity(count);
    for reference in 0..count {
        let raw_alpha = &table.reference_alpha[index][reference];
        if raw_alpha.len() != 23 {
            bail!(
                "element {z} reference {reference} has {} polarizability points, expected 23",
                raw_alpha.len()
            );
        }

        let secondary_index_1based = table.reference_secondary_system[index][reference];
        let hcount = table.hydride_count[index][reference];
        let ascale = table.alpha_scale[index][reference];
        // clsh (the secondary/"hydride" charge), NOT clsq (reference_charge,
        // which is only used later in `model::weight_references` against
        // the atom's real molecular charge). Mixing these up was a real bug
        // caught by validating against the live `dftd4` program: it made
        // `zeta` wildly overestimate the hydride correction whenever
        // `hydride_count > 0`, subtracting more polarizability than the raw
        // reference had and clamping the whole curve to zero at `max(...,
        // 0)` for oxygen's two most physically relevant references.
        let secondary_charge = table.reference_secondary_charge[index][reference];
        let ref_charge = table.reference_charge[index][reference];

        let mut alpha = [0.0f64; 23];
        if secondary_index_1based != 0 {
            // dftd4 quirk, faithfully reproduced (see reference.rs data
            // extraction notes): the secondary-system index is passed
            // directly to the element-property lookups as if it *were* an
            // atomic number, not resolved against the secondary molecule's
            // own composition. This is intentional upstream behavior, not a
            // bug to "fix" here.
            let pseudo_element = secondary_index_1based as usize;
            let secondary_position = (secondary_index_1based - 1) as usize;
            let iz = effective_charge(pseudo_element)?;
            let secondary_gc = hardness(pseudo_element)? * gc;
            let secondary_scale = secondary.scale[secondary_position];
            let secondary_alpha = &secondary.alpha[secondary_position];

            for frequency in 0..23 {
                let hydride_term = secondary_scale
                    * secondary_alpha[frequency]
                    * zeta(ga, secondary_gc, iz, secondary_charge + iz);
                alpha[frequency] =
                    (ascale * (raw_alpha[frequency] - hcount * hydride_term)).max(0.0);
            }
        } else {
            // refsys == 0: dftd4 skips the hydride subtraction outright
            // (`if (abs(is) < 1e-12_wp) cycle`), which for the handful of
            // deliberately zero-filled reference slots (Z=92 ir=3, Z=95
            // ir=5, Z=98 ir=6) leaves `alpha` at zero, since `ascale` is
            // also zero there.
            for frequency in 0..23 {
                alpha[frequency] = (ascale * raw_alpha[frequency]).max(0.0);
            }
        }

        let bucket = buckets[reference];
        references.push(ElementReference {
            cn: table.reference_cn[index][reference],
            charge: ref_charge,
            gaussian_weight_multiplicity: multiplicity_of(bucket.min(19)),
            alpha,
        });
    }
    Ok(references)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream set_refgw seeds bucket zero with one before counting the bare
    /// atomic reference. Its count two gives three Gaussian terms, not one.
    #[test]
    fn d4_zero_coordination_bucket_has_upstream_seed_count() {
        let hydrogen = element_references(1, 3.0, 2.0).unwrap();
        assert_eq!(hydrogen[0].gaussian_weight_multiplicity, 3);
        assert_eq!(hydrogen[1].gaussian_weight_multiplicity, 1);
    }

    #[test]
    fn hydrogen_has_two_references() {
        let refs = element_references(1, 3.0, 2.0).unwrap();
        assert_eq!(refs.len(), 2);
        assert!(refs
            .iter()
            .all(|r| r.alpha.iter().all(|v| v.is_finite() && *v >= 0.0)));
    }

    #[test]
    fn carbon_has_seven_references_spanning_a_wide_cn_range() {
        let refs = element_references(6, 3.0, 2.0).unwrap();
        assert_eq!(refs.len(), 7);
        let max_cn = refs.iter().map(|r| r.cn).fold(0.0, f64::max);
        assert!(
            max_cn > 3.0,
            "expected a highly coordinated carbon reference, got max CN {max_cn}"
        );
    }

    #[test]
    fn the_deliberately_zero_filled_reference_slots_are_exactly_zero() {
        // Z=92 (U) skips ir=3 in the original Fortran data; reproduced here
        // as an explicit zero reference rather than a shorter list.
        let refs = element_references(92, 3.0, 2.0).unwrap();
        assert_eq!(refs.len(), 7);
        let zero_slot = &refs[2]; // ir=3, 0-based index 2
        assert_eq!(zero_slot.cn, 0.0);
        assert_eq!(zero_slot.charge, 0.0);
        assert!(zero_slot.alpha.iter().all(|value| *value == 0.0));
    }
}
