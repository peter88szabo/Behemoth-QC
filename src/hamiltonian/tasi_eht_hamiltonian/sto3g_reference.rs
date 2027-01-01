//! The STO-3G expansion of a Slater function, at unit exponent.
//!
//! An STO-nG basis is a least-squares Gaussian fit to a Slater function of
//! exponent one. Moving it to any other exponent is exact:
//!
//! ```text
//! alpha(zeta) = alpha(1) * zeta^2        d(zeta) = d(1)
//! ```
//!
//! so a shell is fully determined by its `(n, l)` and its Slater exponent.
//! That is all TASI needs: the parameter file gives `zeta` per shell, and this
//! table gives the rest.
//!
//! # Why no element table
//!
//! A tabulated STO-3G basis is already scaled to each element, so using it
//! requires knowing that element's built-in exponent and dividing it back out.
//! That is an extra table, an extra failure mode, and it ties the Gaussian path
//! to a basis-set file it does not otherwise need. Worse, it is easy to get
//! wrong quietly: an earlier revision of this module carried per-element
//! factors whose `n = 3` entries were inconsistent (phosphorus and chlorine
//! implied unit-exponent exponents of 0.5093 and 0.4829 for the same universal
//! expansion), and the accompanying test skipped `n > 2`, so it passed.
//!
//! Scaling the unit-exponent expansion directly removes all of it. The values
//! below are element-independent by construction, and the `1s`, `2s` and `2p`
//! rows were obtained by dividing the tabulated exponents of C, O, P, S and Cl
//! by their scale factors — all five agree to every digit shown.
//!
//! # These numbers are checked against exact Slater integrals
//!
//! A hardcoded table is exactly what goes wrong by one digit unnoticed, so the
//! accompanying test does not compare it against another table. It builds the
//! contracted Gaussian for a range of exponents and separations and compares
//! its overlap against the **exact** Slater overlap from
//! [`crate::integrals::slater_ao`]. A correct STO-3G fit reproduces that to a
//! few times `1e-3`; a mis-scaled row does not come close.

use anyhow::{bail, Result};

/// Number of primitives in the expansion.
pub const PRIMITIVE_COUNT: usize = 3;

/// One shell's unit-exponent expansion: `(exponents, coefficients)`.
pub type UnitExponentExpansion = ([f64; PRIMITIVE_COUNT], [f64; PRIMITIVE_COUNT]);

/// Unit-exponent STO-3G exponents for the `n = 1` shell.
const ALPHA_1: [f64; PRIMITIVE_COUNT] = [2.227_660_58, 0.405_771_16, 0.109_817_51];
/// Unit-exponent STO-3G exponents shared by the `2s` and `2p` shells.
const ALPHA_2: [f64; PRIMITIVE_COUNT] = [0.994_202_73, 0.231_031_33, 0.075_138_56];
/// Unit-exponent STO-3G exponents shared by the `3s` and `3p` shells.
///
/// Obtained from chlorine's tabulated `3sp` shell divided by its scale factor.
/// Phosphorus gives 0.5093 for the same row, which cannot both be right — and
/// the exact-Slater check below says chlorine's is the accurate one (4.7e-3
/// against 2.9e-2), so the phosphorus scale factor, not this row, is what was
/// wrong. This is precisely why the table is validated against integrals rather
/// than against another table.
const ALPHA_3: [f64; PRIMITIVE_COUNT] = [0.482_854_08, 0.134_715_06, 0.052_726_56];

/// Contraction coefficients, one row per shell type.
const COEFFICIENTS_1S: [f64; PRIMITIVE_COUNT] = [0.154_328_97, 0.535_328_14, 0.444_634_54];
const COEFFICIENTS_2S: [f64; PRIMITIVE_COUNT] = [-0.099_967_23, 0.399_512_83, 0.700_115_47];
const COEFFICIENTS_2P: [f64; PRIMITIVE_COUNT] = [0.155_916_27, 0.607_683_72, 0.391_957_39];
const COEFFICIENTS_3S: [f64; PRIMITIVE_COUNT] = [-0.219_620_37, 0.225_595_43, 0.900_398_43];
const COEFFICIENTS_3P: [f64; PRIMITIVE_COUNT] = [0.010_587_60, 0.595_167_01, 0.462_001_01];

/// The unit-exponent expansion for one shell.
///
/// `principal` is `n` and `angular` is `l`.
pub fn unit_exponent_expansion(principal: u8, angular: u8) -> Result<UnitExponentExpansion> {
    match (principal, angular) {
        (1, 0) => Ok((ALPHA_1, COEFFICIENTS_1S)),
        (2, 0) => Ok((ALPHA_2, COEFFICIENTS_2S)),
        (2, 1) => Ok((ALPHA_2, COEFFICIENTS_2P)),
        (3, 0) => Ok((ALPHA_3, COEFFICIENTS_3S)),
        (3, 1) => Ok((ALPHA_3, COEFFICIENTS_3P)),
        _ => bail!(
            "no STO-3G expansion tabulated for the n={principal}, l={angular} shell. The \
             Gaussian path (`gtasi`) covers s and p shells through n = 3; use `tasi`, which \
             needs no Gaussian expansion at all, for anything beyond that."
        ),
    }
}

/// The contracted Gaussian for a shell at a given Slater exponent.
///
/// Returns `(exponents, coefficients)` with the exponents scaled by `zeta^2`.
/// The coefficients are exponent-independent.
pub fn contracted_gaussian(
    principal: u8,
    angular: u8,
    zeta: f64,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if zeta <= 0.0 {
        bail!("Slater exponent must be positive, got {zeta}");
    }
    let (alpha, coefficients) = unit_exponent_expansion(principal, angular)?;
    let scale = zeta * zeta;
    Ok((
        alpha.iter().map(|value| value * scale).collect(),
        coefficients.to_vec(),
    ))
}

/// The Slater exponent a tabulated STO-3G shell was fitted to.
///
/// Hehre, Stewart and Pople, *J. Chem. Phys.* **51**, 2657 (1969), Table I.
///
/// # Why this table has to exist after all
///
/// The module doc above argues against per-element factors, and that argument
/// stands for building the *expansion*: scaling the unit-exponent rows is
/// exact and element-independent.
///
/// It does not stand for interpreting TASI's `zeta`. Tasi and Mizukami call
/// their `zeta` "the scaling factors of the GTO basis functions", and what
/// they scale is the element's tabulated STO-3G, not a unit-exponent Slater
/// function. So the effective orbital exponent is the product
/// `zeta_std * zeta_param`, and recovering `zeta_std` needs exactly the table
/// the doc above wanted to avoid. Reading `zeta` as an absolute exponent
/// instead leaves methane at -52.75 Eh against the paper's -40.41.
///
/// Every value here is checked against the shipped STO-3G basis by
/// `baked_zetas_match_the_basis_set`, so it cannot drift from it silently.
pub fn standard_slater_exponent(element: &str, principal: u8, angular: u8) -> Result<f64> {
    // `d` shells have no STO-3G counterpart, so they take their own shell's
    // `sp` value: it is the exponent that shell of that element was fitted at,
    // and TASI's S and Cl `3d` rows are the only ones affected.
    let shell = (principal, angular.min(1));
    let zeta = match (element, shell) {
        ("H", (1, 0)) => 1.24,
        ("He", (1, 0)) => 1.69,
        ("C", (1, 0)) => 5.67,
        ("C", (2, _)) => 1.72,
        ("N", (1, 0)) => 6.67,
        ("N", (2, _)) => 1.95,
        ("O", (1, 0)) => 7.66,
        ("O", (2, _)) => 2.25,
        ("F", (1, 0)) => 8.65,
        ("F", (2, _)) => 2.55,
        ("S", (1, 0)) => 15.47,
        ("S", (2, _)) => 5.79,
        ("S", (3, _)) => 2.05,
        ("Cl", (1, 0)) => 16.43,
        ("Cl", (2, _)) => 6.26,
        ("Cl", (3, _)) => 2.10,
        _ => bail!(
            "no standard STO-3G exponent for `{element}` shell n={principal} l={angular}"
        ),
    };
    Ok(zeta)
}
