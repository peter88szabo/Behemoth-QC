//! Element and reference data used by the D3 model.
//!
//! The numerical tables extracted from s-dftd3/mctc-lib are retained as one
//! JSON runtime asset under `data/`.

use std::sync::OnceLock;

use anyhow::{bail, Result};
use serde::Deserialize;

pub const MAX_D3_ELEMENT: usize = 103;
const MAX_REFERENCE: usize = 7;
const REFERENCE_SOURCE: &str = include_str!("data/reference_data.json");

#[derive(Debug, Deserialize)]
struct D3Data {
    #[allow(dead_code)]
    source: String,
    #[allow(dead_code)]
    units: String,
    number_of_references: Vec<usize>,
    reference_cn: Vec<f64>,
    reference_c6: Vec<f64>,
    r4r2: Vec<f64>,
    vdw_radii: Vec<f64>,
    covalent_radii: Vec<f64>,
}

static DATA: OnceLock<D3Data> = OnceLock::new();

fn data() -> &'static D3Data {
    DATA.get_or_init(|| load_data().expect("bundled D3 reference data must be valid"))
}

pub fn validate_atomic_number(z: usize) -> Result<()> {
    if z == 0 || z > MAX_D3_ELEMENT {
        bail!("D3 supports atomic numbers 1 through {MAX_D3_ELEMENT}; received {z}");
    }
    Ok(())
}

pub fn number_of_references(z: usize) -> Result<usize> {
    validate_atomic_number(z)?;
    Ok(data().number_of_references[z - 1])
}

pub fn reference_cn(z: usize, reference: usize) -> Result<f64> {
    validate_atomic_number(z)?;
    let count = number_of_references(z)?;
    if reference >= count {
        bail!("D3 reference index {reference} is outside the {count} references for Z={z}");
    }
    Ok(data().reference_cn[reference + MAX_REFERENCE * (z - 1)])
}

/// Reference C6 in the original Fortran array convention.
pub fn reference_c6(z_i: usize, reference_i: usize, z_j: usize, reference_j: usize) -> Result<f64> {
    validate_atomic_number(z_i)?;
    validate_atomic_number(z_j)?;
    if reference_i >= number_of_references(z_i)? || reference_j >= number_of_references(z_j)? {
        bail!("D3 C6 reference index is outside the element reference table");
    }

    // s-dftd3 stores only the lower element triangle in Fortran column-major
    // order: reference index one is fastest, followed by reference index two.
    let (large_z, small_z, large_ref, small_ref) = if z_i > z_j {
        (z_i, z_j, reference_i, reference_j)
    } else {
        (z_j, z_i, reference_j, reference_i)
    };
    let pair = small_z + large_z * (large_z - 1) / 2; // one-based
    let offset = large_ref + MAX_REFERENCE * small_ref + MAX_REFERENCE * MAX_REFERENCE * (pair - 1);
    Ok(data().reference_c6[offset])
}

pub fn covalent_radius(z: usize) -> Result<f64> {
    validate_atomic_number(z)?;
    Ok(data().covalent_radii[z - 1])
}

pub fn r4r2(z: usize) -> Result<f64> {
    validate_atomic_number(z)?;
    Ok(data().r4r2[z - 1])
}

pub fn vdw_radius(z_i: usize, z_j: usize) -> Result<f64> {
    validate_atomic_number(z_i)?;
    validate_atomic_number(z_j)?;
    let (large, small) = if z_i > z_j { (z_i, z_j) } else { (z_j, z_i) };
    let pair = small + large * (large - 1) / 2;
    Ok(data().vdw_radii[pair - 1])
}

fn load_data() -> Result<D3Data> {
    let parsed: D3Data = serde_json::from_str(REFERENCE_SOURCE)
        .map_err(|error| anyhow::anyhow!("invalid bundled D3 JSON data: {error}"))?;

    let expected_pairs = MAX_D3_ELEMENT * (MAX_D3_ELEMENT + 1) / 2;
    if parsed.number_of_references.len() != MAX_D3_ELEMENT
        || parsed.reference_cn.len() != MAX_REFERENCE * MAX_D3_ELEMENT
        || parsed.reference_c6.len() != MAX_REFERENCE * MAX_REFERENCE * expected_pairs
        || parsed.r4r2.len() < MAX_D3_ELEMENT
        || parsed.vdw_radii.len() != expected_pairs
        || parsed.covalent_radii.len() < MAX_D3_ELEMENT
    {
        bail!(
            "bundled D3 data have inconsistent dimensions: refs={}, cn={}, c6={}, r4r2={}, vdw={}, cov={}",
            parsed.number_of_references.len(),
            parsed.reference_cn.len(),
            parsed.reference_c6.len(),
            parsed.r4r2.len(),
            parsed.vdw_radii.len(),
            parsed.covalent_radii.len()
        );
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_tables_have_expected_dimensions_and_landmarks() {
        let data = data();
        assert_eq!(data.number_of_references.len(), 103);
        assert_eq!(data.reference_cn.len(), 7 * 103);
        assert_eq!(number_of_references(6).unwrap(), 5);
        assert!((reference_cn(6, 4).unwrap() - 3.9844).abs() < 1.0e-12);
        assert!((reference_c6(1, 0, 1, 0).unwrap() - 3.0267).abs() < 1.0e-12);
        assert!((covalent_radius(1).unwrap() - 0.806_283_146_504_721_3).abs() < 1.0e-14);
    }
}
