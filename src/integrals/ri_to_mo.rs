//! Fitted (RI) assembly of four-index molecular-orbital integral blocks.
//!
//! This is the density-fitted sibling of [`super::ao_to_mo`]. Where that module
//! contracts exact packed AO integrals, this one contracts the Coulomb-metric
//! whitened three-centre factors of an existing RI-JK fitting domain:
//!
//! ```text
//! (pq|rs) = sum_Q B(pq,Q) B(rs,Q),    B(pq,Q) = sum_P (pq|P) [V^-1/2]_PQ
//! ```
//!
//! The signature deliberately mirrors
//! [`super::ao_to_mo::transform_ao_eri_block_with_memory`], so a response
//! driver selects the fitted or the exact integral source without any other
//! change. The result *approximates* that function's output; the difference is
//! the auxiliary-basis fitting error and is not a reproduction of the exact
//! block. Callers that require exact integrals must keep using `ao_to_mo`.
//!
//! Both index pairs are transformed independently, so the same routine serves
//! restricted `(ov|ov)`/`(oo|vv)` blocks and the unrestricted spin blocks that
//! address alpha and beta orbitals through one combined coefficient matrix.

use std::ops::Range;

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Array4};

use crate::correlation::ri_mp2::factors::transform_three_center_block;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::numeric::linalg::{Backend, LinAlg};
use crate::numeric::memory::MemoryBudget;

/// Whitened three-index factors `B(pq,Q)` for one ordered pair of MO ranges.
///
/// Rows run over the `left` x `right` MO pairs with `right` fastest, matching
/// the row order [`transform_three_center_block`] produces and the reshape
/// convention used by the caller below.
pub(crate) fn whitened_pair_factors(
    provider: &InCoreRiJk,
    coefficients: &Array2<f64>,
    left: &Range<usize>,
    right: &Range<usize>,
    max_memory_mb: usize,
) -> Result<Array2<f64>> {
    let left_orbitals: Vec<usize> = left.clone().collect();
    let right_orbitals: Vec<usize> = right.clone().collect();
    let raw = transform_three_center_block(
        &provider.three_center,
        coefficients,
        &left_orbitals,
        &right_orbitals,
        max_memory_mb,
    )
    .context("failed to transform RI three-centre integrals to the requested MO pair block")?;
    provider
        .metric
        .whiten_rows(&raw)
        .context("failed to apply the Coulomb-metric whitening to an RI MO pair block")
}

/// Assembles one fitted four-index MO block `(first second | third fourth)`.
///
/// Index order matches [`super::ao_to_mo::transform_ao_eri_block_with_memory`]:
/// the returned tensor is indexed `[p, q, r, s]` in chemists' notation with the
/// first range outermost. `max_memory_mb` bounds the intermediate factors and
/// the returned block together, as it does for the exact transformation.
pub fn transform_ri_eri_block_with_memory(
    provider: &InCoreRiJk,
    coefficients: &Array2<f64>,
    first: Range<usize>,
    second: Range<usize>,
    third: Range<usize>,
    fourth: Range<usize>,
    max_memory_mb: usize,
) -> Result<Array4<f64>> {
    let (number_of_aos, number_of_mos) = coefficients.dim();
    if number_of_aos != provider.number_of_aos() {
        bail!(
            "RI MO transformation has {number_of_aos} AO rows but the fitting domain has {}",
            provider.number_of_aos()
        );
    }
    for range in [&first, &second, &third, &fourth] {
        if range.is_empty() {
            bail!("RI MO transformation requires four nonempty orbital ranges");
        }
        if range.end > number_of_mos {
            bail!(
                "RI MO transformation requested orbital {} of {number_of_mos}",
                range.end
            );
        }
    }

    let (n1, n2) = (first.len(), second.len());
    let (n3, n4) = (third.len(), fourth.len());
    let rank = provider.metric_rank();
    let budget = MemoryBudget::from_megabytes(max_memory_mb)?;
    // The two whitened factor blocks and the assembled output coexist. The
    // three-centre transform inside `whitened_pair_factors` budgets its own
    // scratch separately against the same total.
    let elements = [n1 * n2 * rank, n3 * n4 * rank, n1 * n2 * n3 * n4]
        .into_iter()
        .try_fold(0usize, |total, term| total.checked_add(term))
        .context("RI MO transformation block size overflow")?;
    let bytes = elements
        .checked_mul(std::mem::size_of::<f64>())
        .context("RI MO transformation block size overflow")?;
    if bytes > budget.max_bytes() {
        bail!(
            "fitted MO block needs approximately {} MiB, exceeding max_memory_mb={max_memory_mb}",
            bytes.div_ceil(1024 * 1024)
        );
    }

    let left = whitened_pair_factors(provider, coefficients, &first, &second, max_memory_mb)?;
    // The two halves coincide for the common (ov|ov) case. Recomputing is a
    // deliberate simplification: the factor build is far cheaper than the
    // Gram product below, and sharing would require comparing ranges rather
    // than trusting them.
    let right = whitened_pair_factors(provider, coefficients, &third, &fourth, max_memory_mb)?;

    let linalg = LinAlg::new(Backend::Auto)
        .context("failed to initialize linear algebra for the fitted MO block")?;
    let product = linalg.matmul(&left, &right.t().to_owned());
    // `matmul` returns an owned row-major block, so the raw buffer is already
    // in the (first, second, third, fourth) order the reshape below assumes.
    Array4::from_shape_vec((n1, n2, n3, n4), product.into_raw_vec())
        .context("could not shape the fitted four-index MO block")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions};
    use crate::integrals::ao_to_mo::transform_ao_eri_block_with_memory;
    use crate::molecule::Molecule;

    const WATER: &str = "3
water
O 0.000000 0.000000 0.117300
H 0.000000 0.757200 -0.469200
H 0.000000 -0.757200 -0.469200
";

    fn max_absolute_difference(left: &Array4<f64>, right: &Array4<f64>) -> f64 {
        assert_eq!(left.dim(), right.dim(), "compared blocks have unequal shape");
        left.iter()
            .zip(right.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max)
    }

    /// The fitted `(ov|ov)` and `(oo|vv)` blocks are the sole integral input to
    /// the dense response builders, so their agreement with the exact blocks
    /// *is* the accuracy of a fitted response calculation. Both blocks are
    /// checked, because they enter the A and B matrices with different
    /// prefactors and an error in either one moves excitation energies.
    ///
    /// Measured on this fixture: `(ov|ov)` reaches 3.71e-4 Eh and `(oo|vv)`
    /// stays below it. The tolerance is set just above that, so it guards
    /// against a changed convention or a broken metric rather than tracking
    /// ordinary fitting noise. Individual-integral error is not the accuracy
    /// of an excitation energy: the errors cancel substantially in the A and
    /// B matrices, which the response-level tests check separately.
    #[test]
    fn fitted_response_blocks_track_the_exact_transformed_integrals() {
        let representation = RhfBasisRepresentation::Spherical;
        let mut molecule = Molecule::new(WATER).basis("def2-svp");
        let rhf = molecule
            .hartree_fock_closed_shell(&RhfOptions {
                basis_representation: representation,
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                verbosity: 0,
                ..RhfOptions::default()
            })
            .unwrap();
        let exact = rhf
            .packed_ao_electron_repulsion_integrals
            .as_ref()
            .expect("the conventional RHF calculation retains packed ERIs");
        let provider = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();

        let occupied = rhf.occupied_orbitals;
        let number_of_mos = rhf.molecular_orbitals.ncols();
        let occ = 0..occupied;
        let vir = occupied..number_of_mos;

        for (name, (first, second, third, fourth)) in [
            ("(ov|ov)", (occ.clone(), vir.clone(), occ.clone(), vir.clone())),
            ("(oo|vv)", (occ.clone(), occ.clone(), vir.clone(), vir.clone())),
        ] {
            let exact_block = transform_ao_eri_block_with_memory(
                exact,
                &rhf.molecular_orbitals,
                first.clone(),
                second.clone(),
                third.clone(),
                fourth.clone(),
                4096,
            )
            .unwrap();
            let fitted_block = transform_ri_eri_block_with_memory(
                &provider,
                &rhf.molecular_orbitals,
                first,
                second,
                third,
                fourth,
                4096,
            )
            .unwrap();
            let error = max_absolute_difference(&exact_block, &fitted_block);
            assert!(
                error < 1.0e-3,
                "{name} maximum fitted-versus-exact error = {error:e} Eh"
            );
        }
    }

    /// Chemists'-notation index order must match `ao_to_mo` exactly, or the
    /// response builders silently read `(ib|ja)` where they expect `(ia|jb)`.
    /// A block with four distinct range lengths catches a transposed reshape
    /// that equal-sized ranges would hide. These low-index occupied-occupied
    /// pairs fit far better than valence-virtual ones; the measured error is
    /// 3.39e-6 Eh, so a transposition would exceed this tolerance by orders of
    /// magnitude rather than hiding inside it.
    #[test]
    fn fitted_block_index_order_matches_the_exact_transformation() {
        let representation = RhfBasisRepresentation::Spherical;
        let mut molecule = Molecule::new(WATER).basis("def2-svp");
        let rhf = molecule
            .hartree_fock_closed_shell(&RhfOptions {
                basis_representation: representation,
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                verbosity: 0,
                ..RhfOptions::default()
            })
            .unwrap();
        let exact = rhf
            .packed_ao_electron_repulsion_integrals
            .as_ref()
            .expect("the conventional RHF calculation retains packed ERIs");
        let provider = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();

        let (first, second, third, fourth) = (0..2, 2..5, 1..4, 5..9);
        let exact_block = transform_ao_eri_block_with_memory(
            exact,
            &rhf.molecular_orbitals,
            first.clone(),
            second.clone(),
            third.clone(),
            fourth.clone(),
            4096,
        )
        .unwrap();
        let fitted_block = transform_ri_eri_block_with_memory(
            &provider,
            &rhf.molecular_orbitals,
            first,
            second,
            third,
            fourth,
            4096,
        )
        .unwrap();
        assert_eq!(fitted_block.dim(), (2, 3, 3, 4));
        let error = max_absolute_difference(&exact_block, &fitted_block);
        assert!(
            error < 1.0e-5,
            "asymmetric block maximum fitted-versus-exact error = {error:e} Eh"
        );
    }

    #[test]
    fn fitted_block_rejects_empty_and_out_of_range_orbital_selections() {
        let representation = RhfBasisRepresentation::Spherical;
        let molecule = Molecule::new(WATER).basis("def2-svp");
        let provider = InCoreRiJk::new(&molecule, "def2-universal-jkfit", representation).unwrap();
        let coefficients = Array2::<f64>::eye(provider.number_of_aos());
        assert!(transform_ri_eri_block_with_memory(
            &provider, &coefficients, 0..0, 0..2, 0..2, 0..2, 4096
        )
        .is_err());
        assert!(transform_ri_eri_block_with_memory(
            &provider, &coefficients, 0..2, 0..2, 0..2, 0..10_000, 4096
        )
        .is_err());
    }
}
