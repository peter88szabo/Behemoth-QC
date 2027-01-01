//! MO integral blocks from three-index factors: Cholesky vectors or RI.
//!
//! Both arrive as [`CholeskyFactors`] (`B[pair, Q]` over canonical AO pairs;
//! RI factors are whitened by the Coulomb metric), so one route serves both.
//! The MO factors `B_oo`, `B_ov`, `B_vv` are formed once and every block is a
//! single Gram product `B_x^T B_y` over the factor index; the ladder's pair
//! matrices are built block by block (`PackedLadder::from_factors`).

use anyhow::Result;
use ndarray::Array2;
use rayon::prelude::*;

use super::integrals::{axes, CcsdIntegrals, RawBlocks};
use super::integrals_exact::{active_fock, ActiveWindow};
use super::ladder::{Ladder, PackedLadder};
use super::ladder_factor_direct::FactorLadder;
use super::tensor_ops::{gemm, permuted};
use crate::integrals::mo_factors::MoFactors;
use crate::integrals::cholesky_eri::CholeskyFactors;

/// `left^T right` for factor matrices `[Q, l]` and `[Q, r]`.
fn gram(left: &Array2<f64>, right: &Array2<f64>) -> Vec<f64> {
    let (rank, nl) = left.dim();
    let nr = right.ncols();
    let mut output = vec![0.0; nl * nr];
    gemm(
        true,
        false,
        nl,
        nr,
        rank,
        1.0,
        left.as_slice().expect("contiguous factors"),
        right.as_slice().expect("contiguous factors"),
        0.0,
        &mut output,
    );
    output
}

fn block(values: Vec<f64>, shape: (usize, usize, usize, usize)) -> ndarray::Array4<f64> {
    ndarray::Array4::from_shape_vec(shape, values).expect("block shape")
}

/// `direct` rebuilds the ladder from the factors every iteration in blocks
/// of `block_rows` virtual rows; otherwise the pair matrices are stored,
/// built in blocks of `block_rows`.
pub(super) fn factor_integrals(
    coefficients: &Array2<f64>,
    ao_fock: &Array2<f64>,
    factors: &CholeskyFactors,
    window: &ActiveWindow,
    direct: bool,
    block_rows: usize,
) -> Result<CcsdIntegrals> {
    let (o, v) = (window.nocc(), window.nvir());
    let occupied: Vec<usize> = window.occupied.clone().collect();
    let virtuals: Vec<usize> = window.virtuals.clone().collect();
    let b_oo = MoFactors::transform(factors, coefficients, &occupied, &occupied)?.values;
    let b_ov = MoFactors::transform(factors, coefficients, &occupied, &virtuals)?.values;
    let b_vv = MoFactors::transform(factors, coefficients, &virtuals, &virtuals)?.values;
    let b_oo = b_oo.as_standard_layout().into_owned();
    let b_ov = b_ov.as_standard_layout().into_owned();
    let b_vv = b_vv.as_standard_layout().into_owned();

    let ovvv = block(gram(&b_ov, &b_vv), (o, v, v, v));
    let raw = RawBlocks {
        fock: active_fock(coefficients, ao_fock, window),
        oooo: block(gram(&b_oo, &b_oo), (o, o, o, o)),
        ovoo: block(gram(&b_ov, &b_oo), (o, v, o, o)),
        ovov: block(gram(&b_ov, &b_ov), (o, v, o, v)),
        oovv: block(gram(&b_oo, &b_vv), (o, o, v, v)),
        vovv: permuted(&ovvv, axes("ckab", "kcab")),
    };
    drop(ovvv);

    let ladder = if direct {
        Ladder::FactorDirect(FactorLadder::new(b_vv, v, block_rows))
    } else {
        Ladder::Stored(PackedLadder::from_factors(v, b_vv.as_slice().expect("contiguous factors"), b_vv.nrows(), block_rows))
    };
    Ok(CcsdIntegrals::assemble(raw, o, ladder))
}
