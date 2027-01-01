//! Ground-state separation of full Hartree and weighted nonlocal exchange.
//! An exact tensor, kernel-specific RI factors, or controlled Cholesky vectors
//! provide the same J/K interface; the semilocal LibXC part is unaffected.
use super::{CoulombBuild, DftTwoElectronMode, RksOptions};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::integrals::range_separated::CoulombKernel;
use crate::integrals::ri_auxiliary_basis::RiAuxiliaryBasis;
use crate::integrals::{factorized_jk, range_separated_factors, range_separated_molecular};
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;
use anyhow::{ensure, Context, Result};
use ndarray::Array2;

/// A full-range contribution can reuse the Hartree factor set without copying
/// its potentially large pair tensor. Every other component owns its metric.
pub(crate) enum ExchangePart {
    Full(f64),
    Screened(f64, CholeskyFactors),
}

pub(crate) enum SeparatedIntegrals {
    Exact(PackedAoEri),
    Factorized {
        coulomb: CholeskyFactors,
        exchange: Vec<ExchangePart>,
        scratch_bytes: usize,
    },
}

/// True for either RI-JK or the explicitly selected separated Cholesky mode.
pub(crate) fn factorized(o: &RksOptions) -> bool {
    matches!(o.two_electron_mode, DftTwoElectronMode::Rijk(_))
        || o.range_cholesky_threshold.is_some()
}

/// Reserve half the SCF budget for all factors plus construction workspace;
/// the caller reserves the other half for grid/matrices. Standard RI recipes
/// use full+LR fits for mixed CAM exchange, direct SR for screened hybrids,
/// or direct LR for LC hybrids, matching ordinary PySCF DF conventions.
/// Cholesky instead decomposes the positive weighted exchange kernel itself.
pub(crate) fn prepare(
    m: &mut Molecule,
    o: &RksOptions,
    kernel: CoulombKernel,
    exact_remaining: usize,
) -> Result<SeparatedIntegrals> {
    if !factorized(o) {
        return Ok(SeparatedIntegrals::Exact(range_separated_molecular::build(
            m,
            o.basis_representation == RhfBasisRepresentation::Spherical,
            kernel,
            exact_remaining,
        )?));
    }
    let bytes = o
        .max_memory_mb
        .checked_mul(1024 * 1024)
        .context("separated factor budget overflow")?
        / 2;
    // Two factor sets coexist; a third equal share bounds the next setup's
    // temporary caches/metric and the subsequent exchange contraction.
    let per_set = bytes / 3;
    let (coulomb, exchange) = if let Some(threshold) = o.range_cholesky_threshold {
        ensure!(
            matches!(o.two_electron_mode, DftTwoElectronMode::Exact),
            "choose RI or Cholesky, not both"
        );
        #[cfg(any(feature = "openblas", feature = "intel-mkl"))]
        {
            let spherical = o.basis_representation == RhfBasisRepresentation::Spherical;
            let full = range_separated_factors::cholesky(
                m,
                spherical,
                CoulombKernel::Full,
                threshold,
                per_set,
            )?;
            let screened =
                range_separated_factors::cholesky(m, spherical, kernel, threshold, per_set)?;
            (full, vec![ExchangePart::Screened(1.0, screened)])
        }
        #[cfg(not(any(feature = "openblas", feature = "intel-mkl")))]
        {
            let _ = threshold;
            anyhow::bail!("separated Cholesky requires a LAPACK-enabled build")
        }
    } else {
        let DftTwoElectronMode::Rijk(settings) = &o.two_electron_mode else {
            unreachable!()
        };
        let auxiliary = RiAuxiliaryBasis::load_coulomb_exchange(
            m,
            &settings.auxiliary_basis_name,
            o.basis_representation,
        )?;
        let full = range_separated_factors::ri(m, &auxiliary, CoulombKernel::Full, per_set)?;
        let (weight, screened) = range_separated_factors::exchange_components(kernel)?;
        let mut exchange = Vec::new();
        if weight != 0.0 {
            exchange.push(ExchangePart::Full(weight));
        }
        if let Some((weight, radial)) = screened {
            let f = range_separated_factors::ri(m, &auxiliary, radial, per_set)?;
            exchange.push(ExchangePart::Screened(weight, f));
        }
        (full, exchange)
    };
    if o.verbosity > 0 {
        println!("Separated factors: full Hartree rank {}", coulomb.rank());
        for component in &exchange {
            match component {
                ExchangePart::Full(w) => {
                    println!("  Exchange: {w:.8} x full-range factors (reused)")
                }
                ExchangePart::Screened(w, f) => println!(
                    "  Exchange: {w:.8} x kernel-specific factors, rank {}",
                    f.rank()
                ),
            }
        }
        if let Some(t) = o.range_cholesky_threshold {
            println!("  Cholesky residual-diagonal threshold: {t:.3e} Eh");
        }
    }
    Ok(SeparatedIntegrals::Factorized {
        coulomb,
        exchange,
        scratch_bytes: per_set,
    })
}

impl SeparatedIntegrals {
    /// Full-range Hartree, regardless of the exact-exchange interaction.
    pub fn coulomb(
        &self,
        density: &Array2<f64>,
        exact: Option<&PackedAoEri>,
    ) -> Result<CoulombBuild> {
        match self {
            Self::Exact(_) => {
                super::build_coulomb_matrix(density, exact.context("missing full Coulomb ERIs")?)
            }
            Self::Factorized { coulomb, .. } => {
                let matrix = factorized_jk::coulomb(coulomb, density)?;
                let energy = 0.5 * (density * &matrix).sum();
                Ok(CoulombBuild { matrix, energy })
            }
        }
    }
    /// Exchange already contains all SR/LR weights. Restricted callers use
    /// occupation 2 and F=...-K/2; unrestricted callers use occupation 1 and -K.
    pub fn exchange(
        &self,
        density: &Array2<f64>,
        occupied: Option<(&Array2<f64>, usize, f64)>,
    ) -> Result<Array2<f64>> {
        match self {
            Self::Exact(eri) => range_separated_molecular::exchange_matrix(density, eri),
            Self::Factorized {
                coulomb,
                exchange,
                scratch_bytes,
            } => {
                let mut result = Array2::zeros(density.dim());
                for component in exchange {
                    let (coefficient, factors) = match component {
                        ExchangePart::Full(w) => (*w, coulomb),
                        ExchangePart::Screened(w, f) => (*w, f),
                    };
                    if coefficient != 0.0 {
                        result.scaled_add(
                            coefficient,
                            &factorized_jk::exchange(factors, density, occupied, *scratch_bytes)?,
                        );
                    }
                }
                Ok(result)
            }
        }
    }
}
