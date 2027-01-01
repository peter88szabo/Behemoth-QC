//! Full Hartree and screened exchange kernels for adiabatic linear response.
//!
//! In a range-separated hybrid the Hartree Hessian remains 1/r. Only the
//! nonlocal exchange Hessian uses w(r)=a_SR erfc(omega*r)/r + a_LR erf(omega*r)/r.
//! These are derivatives of the same exchange energy used by the SCF; adding
//! an extra global hybrid fraction would count the weights twice.
use super::integral_source::{PreparedIntegrals, ResponseIntegralSource};
use super::types::ExactResponseOptions;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::{
    ao_to_mo::transform_ao_eri_block_with_memory, range_separated::CoulombKernel,
};
use crate::{molecule::Molecule, molecule_integrals::PackedAoEri};
use anyhow::{ensure, Context, Result};
use ndarray::{Array2, Array4};
use std::ops::Range;

impl<'a> PreparedIntegrals<'a> {
    /// Prepare a fixed-omega response from the SCF's exact Hartree tensor.
    /// Reserve half of the stated budget for response vectors, quadrature and
    /// transformations, and count the retained Hartree tensor before allocating
    /// screened exchange. Fitted/CD response requires its own kernel-consistent
    /// factors and is explicitly rejected by this initial exact implementation.
    pub(super) fn prepare_for_range(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
        retained: Option<&'a PackedAoEri>,
        options: &ExactResponseOptions,
        kernel: Option<CoulombKernel>,
    ) -> Result<Self> {
        let Some(kernel) = kernel else {
            return Self::prepare(molecule, representation, retained, options);
        };
        super::environment_guard::ensure_response_supports_environment(
            molecule,
            options.solvent_response,
        )?;
        ensure!(matches!(options.integral_source,ResponseIntegralSource::Exact),
            "range-separated TDDFT/TDA currently requires exact response integrals; RI/CD response is not connected");
        kernel.validate()?;
        let coulomb = retained.context(
            "range-separated response requires an exact SCF retaining full Coulomb ERIs",
        )?;
        let n = coulomb.number_of_aos();
        let pairs = n.checked_mul(n + 1).context("AO pair count overflow")? / 2;
        let bytes = pairs
            .checked_mul(pairs + 1)
            .and_then(|v| v.checked_mul(4))
            .context("packed ERI size overflow")?;
        let budget = options
            .max_memory_mb
            .checked_mul(1024 * 1024)
            .context("response memory budget overflow")?
            / 2;
        let remaining = budget
            .checked_sub(bytes)
            .context("response memory budget cannot retain the full Coulomb tensor")?;
        let exchange = crate::integrals::range_separated_molecular::build(
            &mut molecule.clone(),
            representation == RhfBasisRepresentation::Spherical,
            kernel,
            remaining,
        )?;
        Ok(Self::Separated {
            coulomb,
            exchange: Box::new(exchange),
        })
    }

    /// Transform an exchange block in chemists' notation. For separated
    /// sources its HF fractions are already included; global/fitted sources
    /// retain the ordinary full-Coulomb convention and external fraction.
    pub(super) fn exchange_block(
        &self,
        coefficients: &Array2<f64>,
        first: Range<usize>,
        second: Range<usize>,
        third: Range<usize>,
        fourth: Range<usize>,
        max_memory_mb: usize,
    ) -> Result<Array4<f64>> {
        match self {
            Self::Separated { exchange, .. } => transform_ao_eri_block_with_memory(
                exchange,
                coefficients,
                first,
                second,
                third,
                fourth,
                max_memory_mb,
            ),
            _ => self.block(coefficients, first, second, third, fourth, max_memory_mb),
        }
    }
}

/// Replace the B-matrix's global exchange by screened exchange in one spin
/// block (or the restricted singlet block). The A matrix already uses the
/// separately transformed (ij|ab)_w block. B needs (ib|ja)_w; its Coulomb and
/// semilocal terms must remain untouched. Offsets index alpha/beta blocks.
pub(super) fn correct_exchange_b(
    b: &mut Array2<f64>,
    full: &Array4<f64>,
    screened: &Array4<f64>,
    offset: usize,
    fraction: f64,
) {
    let (no, nv, _, _) = full.dim();
    for i in 0..no {
        for a in 0..nv {
            for j in 0..no {
                for v in 0..nv {
                    b[(offset + i * nv + a, offset + j * nv + v)] +=
                        fraction * (full[(i, v, j, a)] - screened[(i, v, j, a)]);
                }
            }
        }
    }
}
