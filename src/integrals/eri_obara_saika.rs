//! Contracted and molecular-facing Obara-Saika electron-repulsion integrals.
//!
//! The optimized HGP recurrence engine lives in eri_obara_saika_primitive.
//! This layer performs Cartesian primitive normalization, factors a contracted
//! shell into radial coefficients and component scales, and exposes scalar and
//! whole-shell ERI APIs.

use crate::integrals::eri_mcmurchie::primitive_norm;
pub use crate::integrals::eri_mcmurchie::{ContrGau, ContractedGaussian};

pub use super::eri_obara_saika_primitive::{
    canonical_quartets, dense, n_cart, n_cart_cum, CartTable, KetRoute, OsEngine, OsShell,
    PreparedOsShellPair, QuartetKey,
};

// The hybrid shell-block kernels are kept outside the general OS interface.
// They are selected explicitly by the molecular ERI driver and retain this
// module's public OS functions as the unmodified pure-OS implementation.
#[path = "eri_obara_saika_hybrid.rs"]
pub(crate) mod hybrid;

/// Builds an OS shell from basis-library coefficients that multiply normalized
/// Cartesian primitives. The individual Cartesian normalization factors are
/// stored separately so the optimized vertical recurrence runs once per shell.
pub fn os_shell_from_normalized_ao(ao: ContractedGaussian<'_>) -> OsShell {
    let angular_momentum = angular_momentum(ao.angular);
    let reference = [angular_momentum as isize, 0, 0];
    let radial_coefficients = ao
        .exponents
        .iter()
        .zip(ao.coefficients)
        .map(|(&exponent, &coefficient)| coefficient * primitive_norm(exponent, &reference))
        .collect();

    OsShell::from_factorized(
        *ao.center,
        angular_momentum,
        ao.exponents.to_vec(),
        radial_coefficients,
        component_scales(angular_momentum, ao.exponents[0]),
    )
}

/// Builds an OS shell from coefficients already multiplying normalized
/// primitives for one Cartesian component.
///
/// This form supports standalone ContrGau inputs. The supplied component
/// coefficient vector is divided by its component scale to recover the common
/// radial contraction.
pub fn os_shell_from_contracted_gaussian(ao: &ContrGau) -> OsShell {
    let angular_momentum = angular_momentum(&ao.l);
    let component_scale = component_scale(angular_momentum, &ao.l, ao.expos[0]);
    let radial_coefficients = ao
        .coefs
        .iter()
        .map(|&coefficient| coefficient / component_scale)
        .collect();

    OsShell::from_factorized(
        ao.cent,
        angular_momentum,
        ao.expos.clone(),
        radial_coefficients,
        component_scales(angular_momentum, ao.expos[0]),
    )
}
/// Contracted Cartesian AO ERI using the same slice-based calling convention
/// as the McMurchie general ERI API.
#[allow(clippy::too_many_arguments)]
pub fn eri_ao_quartet_obara_saika_slices(
    engine: &mut OsEngine,
    l_a: &[isize; 3],
    l_b: &[isize; 3],
    l_c: &[isize; 3],
    l_d: &[isize; 3],
    exponents_a: &[f64],
    exponents_b: &[f64],
    exponents_c: &[f64],
    exponents_d: &[f64],
    coefficients_a: &[f64],
    coefficients_b: &[f64],
    coefficients_c: &[f64],
    coefficients_d: &[f64],
    center_a: &[f64; 3],
    center_b: &[f64; 3],
    center_c: &[f64; 3],
    center_d: &[f64; 3],
) -> f64 {
    eri_ao_quartet_obara_saika(
        engine,
        ContractedGaussian::new(center_a, l_a, exponents_a, coefficients_a),
        ContractedGaussian::new(center_b, l_b, exponents_b, coefficients_b),
        ContractedGaussian::new(center_c, l_c, exponents_c, coefficients_c),
        ContractedGaussian::new(center_d, l_d, exponents_d, coefficients_d),
    )
}

/// Evaluates one contracted Cartesian AO quartet using the optimized OS engine.
///
/// For bulk molecular work, prefer eri_shell_block_obara_saika. It exposes the
/// optimized whole-shell path and avoids rebuilding shell normalization data
/// for individual AO quartets.
pub fn eri_ao_quartet_obara_saika(
    engine: &mut OsEngine,
    a: ContractedGaussian<'_>,
    b: ContractedGaussian<'_>,
    c: ContractedGaussian<'_>,
    d: ContractedGaussian<'_>,
) -> f64 {
    let a_shell = os_shell_from_normalized_ao(a);
    let b_shell = os_shell_from_normalized_ao(b);
    let c_shell = os_shell_from_normalized_ao(c);
    let d_shell = os_shell_from_normalized_ao(d);
    let mut block =
        vec![0.0; n_cart(a_shell.l) * n_cart(b_shell.l) * n_cart(c_shell.l) * n_cart(d_shell.l)];
    engine.eri_shell_block(&a_shell, &b_shell, &c_shell, &d_shell, &mut block);

    let ia = shell_component_index(a.angular);
    let ib = shell_component_index(b.angular);
    let ic = shell_component_index(c.angular);
    let id = shell_component_index(d.angular);
    let nb = n_cart(b_shell.l);
    let nc = n_cart(c_shell.l);
    let nd = n_cart(d_shell.l);
    block[(ia * nb + ib) * (nc * nd) + ic * nd + id]
}

/// Evaluates one fully normalized standalone contracted Gaussian quartet.
/// The coefficients in ContrGau already include the desired primitive and
/// contraction normalization, so they multiply bare Cartesian primitives.
pub fn eri_contr_gau_obara_saika(
    engine: &mut OsEngine,
    a: &ContrGau,
    b: &ContrGau,
    c: &ContrGau,
    d: &ContrGau,
) -> f64 {
    let a_shell = os_shell_from_contracted_gaussian(a);
    let b_shell = os_shell_from_contracted_gaussian(b);
    let c_shell = os_shell_from_contracted_gaussian(c);
    let d_shell = os_shell_from_contracted_gaussian(d);
    let mut block =
        vec![0.0; n_cart(a_shell.l) * n_cart(b_shell.l) * n_cart(c_shell.l) * n_cart(d_shell.l)];
    engine.eri_shell_block(&a_shell, &b_shell, &c_shell, &d_shell, &mut block);

    let ia = shell_component_index(&a.l);
    let ib = shell_component_index(&b.l);
    let ic = shell_component_index(&c.l);
    let id = shell_component_index(&d.l);
    let nb = n_cart(b_shell.l);
    let nc = n_cart(c_shell.l);
    let nd = n_cart(d_shell.l);
    block[(ia * nb + ib) * (nc * nd) + ic * nd + id]
}

/// Evaluates every Cartesian AO integral belonging to one shell quartet.
///
/// The output layout is a, b, c, d with d contiguous. Its required length is
/// ncart(la) times ncart(lb) times ncart(lc) times ncart(ld).
pub fn eri_shell_block_obara_saika(
    engine: &mut OsEngine,
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    output: &mut [f64],
) {
    engine.eri_shell_block(a, b, c, d, output);
}

fn angular_momentum(angular: &[isize; 3]) -> usize {
    assert!(angular.iter().all(|&value| value >= 0));
    angular.iter().map(|&value| value as usize).sum()
}

fn component_scale(angular_momentum: usize, angular: &[isize; 3], exponent: f64) -> f64 {
    let reference = [angular_momentum as isize, 0, 0];
    primitive_norm(exponent, angular) / primitive_norm(exponent, &reference)
}

fn component_scales(angular_momentum: usize, exponent: f64) -> Vec<f64> {
    let mut scales = Vec::with_capacity(n_cart(angular_momentum));
    for lx in (0..=angular_momentum).rev() {
        for ly in (0..=angular_momentum - lx).rev() {
            let lz = angular_momentum - lx - ly;
            let angular = [lx as isize, ly as isize, lz as isize];
            scales.push(component_scale(angular_momentum, &angular, exponent));
        }
    }
    scales
}

fn shell_component_index(angular: &[isize; 3]) -> usize {
    let angular_momentum = angular_momentum(angular);
    let dense_index = dense(
        angular[0] as usize,
        angular[1] as usize,
        angular[2] as usize,
    );
    let shell_start = if angular_momentum == 0 {
        0
    } else {
        n_cart_cum(angular_momentum - 1)
    };
    dense_index - shell_start
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::eri_mcmurchie::EriEngine;

    #[test]
    fn os_matches_mcmurchie_for_contracted_cartesian_quartets() {
        let center_a = [0.0, 0.0, 0.0];
        let center_b = [0.3, -0.2, 1.1];
        let center_c = [-0.5, 0.7, -0.4];
        let center_d = [0.9, 0.1, 0.2];
        let exponents_a = [3.4, 0.62, 0.17];
        let exponents_b = [1.1, 0.31];
        let exponents_c = [0.83];
        let exponents_d = [0.55];
        let coefficients_a = [0.154, 0.535, 0.445];
        let coefficients_b = [0.4, 0.7];
        let coefficients_c = [1.0];
        let coefficients_d = [1.0];
        let angular_a = [2, 0, 0];
        let angular_b = [0, 1, 0];
        let angular_c = [1, 0, 1];
        let angular_d = [0, 0, 0];

        let a = ContractedGaussian::new(&center_a, &angular_a, &exponents_a, &coefficients_a);
        let b = ContractedGaussian::new(&center_b, &angular_b, &exponents_b, &coefficients_b);
        let c = ContractedGaussian::new(&center_c, &angular_c, &exponents_c, &coefficients_c);
        let d = ContractedGaussian::new(&center_d, &angular_d, &exponents_d, &coefficients_d);

        let reference = EriEngine::new().eri_ao_quartet(a, b, c, d);
        let value = eri_ao_quartet_obara_saika(&mut OsEngine::new(), a, b, c, d);
        let tolerance = 1.0e-12 * reference.abs().max(1.0);
        assert!((value - reference).abs() <= tolerance);
    }
}
