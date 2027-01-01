//! Contracted hybrid ERIs with fused analytical centre derivatives.
//!
//! The APIs in this file are separate from the energy-only ERI APIs. Calling an
//! energy function therefore retains the original scalar kernels and scratch
//! footprint. Calling a derivative function evaluates each ERI and its twelve
//! centre derivatives together, selecting the explicit low-angular-momentum
//! formulas when available and the general Obara-Saika recurrence otherwise.

pub use crate::integrals::eri_gradient::EriValueAndGradient;

use crate::integrals::eri_gradient::{EriJet, PreparedGradientShellPair};
use crate::integrals::eri_mcmurchie::{ContrGau, ContractedGaussian};
use crate::integrals::eri_obara_saika::{
    os_shell_from_contracted_gaussian, os_shell_from_normalized_ao, OsShell,
};
use crate::integrals::eri_obara_saika_gradient_primitive::OsGradientEngine;
use crate::integrals::eri_obara_saika_hybrid_gradient::try_eri_shell_block_prepared_screened_value_and_grad;
use crate::integrals::eri_obara_saika_primitive::{
    dense, n_cart, n_cart_cum, KetRoute, PreparedOsShellPair,
};

/// Reusable buffers for pure and hybrid Obara-Saika ERI derivatives.
#[derive(Clone, Debug, Default)]
pub struct EriGradientEngine {
    obara_saika: OsGradientEngine,
    shell_block: Vec<EriJet>,
}

impl EriGradientEngine {
    pub fn new() -> Self {
        Self::default()
    }

    /// Selects the general OS ket recurrence route used by fallback blocks.
    pub fn set_ket_route(&mut self, route: KetRoute) {
        self.obara_saika.route = route;
    }

    pub(crate) fn current_jets(&self, length: usize) -> &[EriJet] {
        &self.shell_block[..length]
    }

    fn ensure_shell_block(&mut self, length: usize) {
        if self.shell_block.len() < length {
            self.shell_block.resize(length, EriJet::ZERO);
        }
    }

    /// Decorates standalone energy pairs before entering the reusable path.
    ///
    /// Molecular gradient calculations bypass this wrapper because they retain
    /// the decorated pair arrays for the complete shell-quartet traversal.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_prepared_jets(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        bra_pairs: &PreparedOsShellPair,
        ket_pairs: &PreparedOsShellPair,
        primitive_tolerance: f64,
        use_hybrid: bool,
    ) -> &[EriJet] {
        let gradient_bra_pairs = PreparedGradientShellPair::from_energy_pair(bra_pairs, 0, 1);
        let gradient_ket_pairs = PreparedGradientShellPair::from_energy_pair(ket_pairs, 2, 3);
        self.evaluate_prepared_gradient_jets(
            a,
            b,
            c,
            d,
            &gradient_bra_pairs,
            &gradient_ket_pairs,
            primitive_tolerance,
            use_hybrid,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn evaluate_prepared_gradient_jets(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        bra_pairs: &PreparedGradientShellPair,
        ket_pairs: &PreparedGradientShellPair,
        primitive_tolerance: f64,
        use_hybrid: bool,
    ) -> &[EriJet] {
        let length = n_cart(a.l) * n_cart(b.l) * n_cart(c.l) * n_cart(d.l);
        self.ensure_shell_block(length);
        let output = &mut self.shell_block[..length];
        let handled_by_explicit = use_hybrid
            && try_eri_shell_block_prepared_screened_value_and_grad(
                a,
                b,
                c,
                d,
                bra_pairs,
                ket_pairs,
                primitive_tolerance,
                output,
            );
        if !handled_by_explicit {
            self.obara_saika.eri_shell_block_prepared_screened(
                a,
                b,
                c,
                d,
                bra_pairs,
                ket_pairs,
                primitive_tolerance,
                output,
            );
        }
        &self.shell_block[..length]
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eri_shell_block_prepared(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        bra_pairs: &PreparedOsShellPair,
        ket_pairs: &PreparedOsShellPair,
        primitive_tolerance: f64,
        use_hybrid: bool,
        output: &mut [EriValueAndGradient],
    ) {
        let length = n_cart(a.l) * n_cart(b.l) * n_cart(c.l) * n_cart(d.l);
        let source = self.evaluate_prepared_jets(
            a,
            b,
            c,
            d,
            bra_pairs,
            ket_pairs,
            primitive_tolerance,
            use_hybrid,
        );
        assert_eq!(output.len(), length);
        for (destination, &integral) in output.iter_mut().zip(source) {
            *destination = integral.into_public();
        }
    }
}

/// Evaluates a pure Obara-Saika shell block and all centre derivatives.
pub fn eri_shell_block_obara_saika_value_and_grad(
    engine: &mut EriGradientEngine,
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    output: &mut [EriValueAndGradient],
) {
    evaluate_shell_block(engine, a, b, c, d, false, output);
}

/// Evaluates a hybrid explicit/OS shell block and all centre derivatives.
pub fn eri_shell_block_hybrid_obara_saika_value_and_grad(
    engine: &mut EriGradientEngine,
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    output: &mut [EriValueAndGradient],
) {
    evaluate_shell_block(engine, a, b, c, d, true, output);
}

fn evaluate_shell_block(
    engine: &mut EriGradientEngine,
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    use_hybrid: bool,
    output: &mut [EriValueAndGradient],
) {
    let bra_pairs = PreparedOsShellPair::from_shells(a, b);
    let ket_pairs = PreparedOsShellPair::from_shells(c, d);
    engine.eri_shell_block_prepared(a, b, c, d, &bra_pairs, &ket_pairs, 0.0, use_hybrid, output);
}

/// Evaluates one normalized contracted Cartesian AO quartet with the pure
/// Obara-Saika derivative engine.
pub fn eri_ao_quartet_obara_saika_value_and_grad(
    engine: &mut EriGradientEngine,
    a: ContractedGaussian<'_>,
    b: ContractedGaussian<'_>,
    c: ContractedGaussian<'_>,
    d: ContractedGaussian<'_>,
) -> EriValueAndGradient {
    evaluate_normalized_ao_quartet(engine, a, b, c, d, false)
}

/// Evaluates one normalized contracted Cartesian AO quartet with the hybrid
/// explicit/OS derivative engine.
pub fn eri_ao_quartet_hybrid_obara_saika_value_and_grad(
    engine: &mut EriGradientEngine,
    a: ContractedGaussian<'_>,
    b: ContractedGaussian<'_>,
    c: ContractedGaussian<'_>,
    d: ContractedGaussian<'_>,
) -> EriValueAndGradient {
    evaluate_normalized_ao_quartet(engine, a, b, c, d, true)
}

/// Slice-based form of the hybrid normalized contracted AO API.
#[allow(clippy::too_many_arguments)]
pub fn eri_ao_quartet_hybrid_obara_saika_value_and_grad_slices(
    engine: &mut EriGradientEngine,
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
) -> EriValueAndGradient {
    eri_ao_quartet_hybrid_obara_saika_value_and_grad(
        engine,
        ContractedGaussian::new(center_a, l_a, exponents_a, coefficients_a),
        ContractedGaussian::new(center_b, l_b, exponents_b, coefficients_b),
        ContractedGaussian::new(center_c, l_c, exponents_c, coefficients_c),
        ContractedGaussian::new(center_d, l_d, exponents_d, coefficients_d),
    )
}

/// Evaluates one quartet whose coefficients already include primitive and
/// contraction normalization.
pub fn eri_contr_gau_hybrid_obara_saika_value_and_grad(
    engine: &mut EriGradientEngine,
    a: &ContrGau,
    b: &ContrGau,
    c: &ContrGau,
    d: &ContrGau,
) -> EriValueAndGradient {
    let a_shell = os_shell_from_contracted_gaussian(a);
    let b_shell = os_shell_from_contracted_gaussian(b);
    let c_shell = os_shell_from_contracted_gaussian(c);
    let d_shell = os_shell_from_contracted_gaussian(d);
    evaluate_selected_component(
        engine, &a_shell, &b_shell, &c_shell, &d_shell, &a.l, &b.l, &c.l, &d.l, true,
    )
}

fn evaluate_normalized_ao_quartet(
    engine: &mut EriGradientEngine,
    a: ContractedGaussian<'_>,
    b: ContractedGaussian<'_>,
    c: ContractedGaussian<'_>,
    d: ContractedGaussian<'_>,
    use_hybrid: bool,
) -> EriValueAndGradient {
    let a_shell = os_shell_from_normalized_ao(a);
    let b_shell = os_shell_from_normalized_ao(b);
    let c_shell = os_shell_from_normalized_ao(c);
    let d_shell = os_shell_from_normalized_ao(d);
    evaluate_selected_component(
        engine, &a_shell, &b_shell, &c_shell, &d_shell, a.angular, b.angular, c.angular, d.angular,
        use_hybrid,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_selected_component(
    engine: &mut EriGradientEngine,
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    angular_a: &[isize; 3],
    angular_b: &[isize; 3],
    angular_c: &[isize; 3],
    angular_d: &[isize; 3],
    use_hybrid: bool,
) -> EriValueAndGradient {
    let length = n_cart(a.l) * n_cart(b.l) * n_cart(c.l) * n_cart(d.l);
    let bra_pairs = PreparedOsShellPair::from_shells(a, b);
    let ket_pairs = PreparedOsShellPair::from_shells(c, d);
    engine.evaluate_prepared_jets(a, b, c, d, &bra_pairs, &ket_pairs, 0.0, use_hybrid);

    let ia = shell_component_index(angular_a);
    let ib = shell_component_index(angular_b);
    let ic = shell_component_index(angular_c);
    let id = shell_component_index(angular_d);
    let nb = n_cart(b.l);
    let nc = n_cart(c.l);
    let nd = n_cart(d.l);
    let index = (ia * nb + ib) * (nc * nd) + ic * nd + id;
    debug_assert!(index < length);
    engine.shell_block[index].into_public()
}

fn shell_component_index(angular: &[isize; 3]) -> usize {
    assert!(angular.iter().all(|&component| component >= 0));
    let angular_momentum: usize = angular.iter().map(|&component| component as usize).sum();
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
    use crate::integrals::eri_obara_saika::{
        eri_ao_quartet_obara_saika, hybrid::try_eri_shell_block_prepared_screened,
    };
    use crate::integrals::eri_obara_saika_primitive::OsEngine;

    const CONTRACTED_ANGULAR: [[isize; 3]; 4] = [[1, 1, 0], [0, 1, 0], [0, 0, 2], [0, 0, 0]];
    const CONTRACTED_EXPONENTS: [[f64; 2]; 4] =
        [[0.43, 1.27], [0.58, 1.61], [0.37, 1.08], [0.71, 1.94]];
    const CONTRACTED_COEFFICIENTS: [[f64; 2]; 4] =
        [[0.63, 0.29], [0.54, -0.16], [0.71, 0.21], [0.48, 0.39]];

    fn shell(center: [f64; 3], angular_momentum: usize, exponent: f64) -> OsShell {
        let component_count = n_cart(angular_momentum);
        let scales = (0..component_count)
            .map(|component| 0.81 + 0.07 * component as f64)
            .collect();
        OsShell::from_factorized(center, angular_momentum, vec![exponent], vec![0.73], scales)
    }

    fn energy_block(shells: &[OsShell; 4], use_hybrid: bool) -> Vec<f64> {
        let [a, b, c, d] = shells;
        let bra_pairs = PreparedOsShellPair::from_shells(a, b);
        let ket_pairs = PreparedOsShellPair::from_shells(c, d);
        let length = n_cart(a.l) * n_cart(b.l) * n_cart(c.l) * n_cart(d.l);
        let mut output = vec![0.0; length];
        let explicit = use_hybrid
            && try_eri_shell_block_prepared_screened(
                a,
                b,
                c,
                d,
                &bra_pairs,
                &ket_pairs,
                0.0,
                &mut output,
            );
        if !explicit {
            OsEngine::new().eri_shell_block_prepared_screened(
                a,
                b,
                c,
                d,
                &bra_pairs,
                &ket_pairs,
                0.0,
                &mut output,
            );
        }
        output
    }

    fn contracted_aos<'a>(centers: &'a [[f64; 3]; 4]) -> [ContractedGaussian<'a>; 4] {
        std::array::from_fn(|index| {
            ContractedGaussian::new(
                &centers[index],
                &CONTRACTED_ANGULAR[index],
                &CONTRACTED_EXPONENTS[index],
                &CONTRACTED_COEFFICIENTS[index],
            )
        })
    }

    fn contracted_energy(centers: &[[f64; 3]; 4]) -> f64 {
        let [a, b, c, d] = contracted_aos(centers);
        eri_ao_quartet_obara_saika(&mut OsEngine::new(), a, b, c, d)
    }

    fn contracted_value_and_gradient(
        centers: &[[f64; 3]; 4],
        use_hybrid: bool,
    ) -> EriValueAndGradient {
        let [a, b, c, d] = contracted_aos(centers);
        let mut engine = EriGradientEngine::new();
        if use_hybrid {
            eri_ao_quartet_hybrid_obara_saika_value_and_grad(&mut engine, a, b, c, d)
        } else {
            eri_ao_quartet_obara_saika_value_and_grad(&mut engine, a, b, c, d)
        }
    }

    fn assert_block_derivatives(pattern: [usize; 4], expect_explicit: bool) {
        let shells = [
            shell([0.13, -0.21, 0.37], pattern[0], 0.83),
            shell([0.74, 0.29, -0.18], pattern[1], 1.07),
            shell([-0.46, 0.68, 0.11], pattern[2], 0.61),
            shell([0.35, -0.57, 0.92], pattern[3], 1.29),
        ];
        let bra_pairs = PreparedOsShellPair::from_shells(&shells[0], &shells[1]);
        let ket_pairs = PreparedOsShellPair::from_shells(&shells[2], &shells[3]);
        let length = energy_block(&shells, true).len();
        let mut probe = vec![0.0; length];
        let is_explicit = try_eri_shell_block_prepared_screened(
            &shells[0], &shells[1], &shells[2], &shells[3], &bra_pairs, &ket_pairs, 0.0, &mut probe,
        );
        assert_eq!(is_explicit, expect_explicit);

        let mut analytical = vec![EriValueAndGradient::default(); length];
        eri_shell_block_hybrid_obara_saika_value_and_grad(
            &mut EriGradientEngine::new(),
            &shells[0],
            &shells[1],
            &shells[2],
            &shells[3],
            &mut analytical,
        );
        let reference = energy_block(&shells, true);
        for (integral, &expected) in analytical.iter().zip(&reference) {
            let tolerance = 3.0e-11 * expected.abs().max(1.0);
            assert!((integral.value - expected).abs() <= tolerance);
        }

        let step = 1.0e-5;
        for center in 0..4 {
            for axis in 0..3 {
                let mut plus = shells.clone();
                let mut minus = shells.clone();
                plus[center].cent[axis] += step;
                minus[center].cent[axis] -= step;
                let plus_values = energy_block(&plus, true);
                let minus_values = energy_block(&minus, true);
                for integral in 0..length {
                    let finite_difference =
                        (plus_values[integral] - minus_values[integral]) / (2.0 * step);
                    let tolerance = 8.0e-7 * finite_difference.abs().max(1.0);
                    assert!(
                        (analytical[integral].center_derivatives[center][axis]
                            - finite_difference)
                            .abs()
                            <= tolerance,
                        "pattern {pattern:?}, integral {integral}, center {center}, axis {axis}: analytical {:.12e}, finite difference {finite_difference:.12e}",
                        analytical[integral].center_derivatives[center][axis]
                    );
                }
            }
        }

        for integral in analytical {
            for axis in 0..3 {
                let translation_sum = (0..4)
                    .map(|center| integral.center_derivatives[center][axis])
                    .sum::<f64>();
                assert!(translation_sum.abs() < 2.0e-10);
            }
        }
    }

    #[test]
    fn every_explicit_energy_block_has_correct_fused_derivatives() {
        let patterns = [
            [0, 0, 0, 0],
            [1, 0, 0, 0],
            [1, 1, 0, 0],
            [1, 0, 1, 0],
            [2, 0, 0, 0],
            [2, 0, 1, 0],
            [1, 1, 1, 0],
            [2, 1, 0, 0],
            [2, 1, 1, 0],
            [2, 0, 1, 1],
            [2, 0, 2, 0],
        ];
        for pattern in patterns {
            assert_block_derivatives(pattern, true);
        }
    }

    #[test]
    fn explicit_dpds_gradient_has_correct_fused_derivatives() {
        // The scalar energy engine deliberately uses its faster general
        // recurrence for this block. The fused-gradient engine retains its
        // independently validated explicit kernel.
        assert_block_derivatives([2, 1, 2, 0], false);
    }

    #[test]
    fn rijk_constant_partner_vrr_matches_energy_finite_differences() {
        for dummy_on_bra in [false, true] {
            for coincident_orbitals in [false, true] {
                let mut shells = [
                    shell([0.13, -0.21, 0.37], 2, 0.83),
                    shell([0.74, 0.29, -0.18], 1, 1.07),
                    shell([-0.46, 0.68, 0.11], 3, 0.61),
                    OsShell { cent: [0.35, -0.57, 0.92], l: 0,
                        expos: vec![0.0], coefs: vec![1.0], scale: vec![1.0] },
                ];
                if coincident_orbitals { shells[1].cent = shells[0].cent; }
                if dummy_on_bra { shells.swap(0, 2); shells.swap(1, 3); }
                let values = energy_block(&shells, false);
                let mut finite_differences = Vec::new();
                let step = 1e-5;
                for center in 0..4 {
                    for axis in 0..3 {
                        let mut plus = shells.clone();
                        let mut minus = shells.clone();
                        plus[center].cent[axis] += step;
                        minus[center].cent[axis] -= step;
                        finite_differences.push(energy_block(&plus, false).iter()
                            .zip(energy_block(&minus, false)).map(|(p, m)| (p - m) / (2.0 * step))
                            .collect::<Vec<_>>());
                    }
                }
                for route in [KetRoute::Vertical, KetRoute::ElectronTransfer, KetRoute::Auto] {
                    let mut engine = EriGradientEngine::new();
                    engine.set_ket_route(route);
                    let mut actual = vec![EriValueAndGradient::default(); values.len()];
                    eri_shell_block_obara_saika_value_and_grad(&mut engine,
                        &shells[0], &shells[1], &shells[2], &shells[3], &mut actual);
                    for (index, integral) in actual.iter().enumerate() {
                        assert!((integral.value - values[index]).abs() < 1e-10);
                        for center in 0..4 {
                            for axis in 0..3 {
                                let fd = finite_differences[3 * center + axis][index];
                                assert!((integral.center_derivatives[center][axis] - fd).abs()
                                    < 1e-7 * fd.abs().max(1.0),
                                    "dummy bra={dummy_on_bra}, coincident={coincident_orbitals}, {route:?}, {index}/{center}/{axis}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn general_os_fallback_has_correct_fused_derivatives() {
        assert_block_derivatives([3, 0, 1, 0], false);
    }

    #[test]
    fn normalized_multi_primitive_contraction_has_correct_derivatives() {
        let centers = [
            [0.14, -0.26, 0.39],
            [0.82, 0.31, -0.17],
            [-0.51, 0.73, 0.08],
            [0.29, -0.62, 0.96],
        ];
        let hybrid = contracted_value_and_gradient(&centers, true);
        let pure_os = contracted_value_and_gradient(&centers, false);
        let reference = contracted_energy(&centers);
        assert!((hybrid.value - reference).abs() < 2.0e-12);
        assert!((pure_os.value - reference).abs() < 2.0e-12);

        let step = 1.0e-5;
        for center in 0..4 {
            for axis in 0..3 {
                let mut plus = centers;
                let mut minus = centers;
                plus[center][axis] += step;
                minus[center][axis] -= step;
                let finite_difference =
                    (contracted_energy(&plus) - contracted_energy(&minus)) / (2.0 * step);
                let tolerance = 1.0e-6 * finite_difference.abs().max(1.0);
                assert!(
                    (hybrid.center_derivatives[center][axis] - finite_difference).abs()
                        <= tolerance,
                    "contracted center {center}, axis {axis}: analytical {:.12e}, finite difference {finite_difference:.12e}",
                    hybrid.center_derivatives[center][axis]
                );
                assert!(
                    (pure_os.center_derivatives[center][axis]
                        - hybrid.center_derivatives[center][axis])
                        .abs()
                        < 2.0e-11
                );
            }
        }
    }

    #[test]
    fn vertical_and_electron_transfer_routes_give_the_same_gradient() {
        let pattern = [1, 0, 2, 0];
        let shells = [
            shell([0.13, -0.21, 0.37], pattern[0], 0.83),
            shell([0.74, 0.29, -0.18], pattern[1], 1.07),
            shell([-0.46, 0.68, 0.11], pattern[2], 0.61),
            shell([0.35, -0.57, 0.92], pattern[3], 1.29),
        ];
        let length = energy_block(&shells, false).len();
        let mut vertical = vec![EriValueAndGradient::default(); length];
        let mut transfer = vec![EriValueAndGradient::default(); length];
        let mut vertical_engine = EriGradientEngine::new();
        vertical_engine.set_ket_route(KetRoute::Vertical);
        eri_shell_block_obara_saika_value_and_grad(
            &mut vertical_engine,
            &shells[0],
            &shells[1],
            &shells[2],
            &shells[3],
            &mut vertical,
        );
        let mut transfer_engine = EriGradientEngine::new();
        transfer_engine.set_ket_route(KetRoute::ElectronTransfer);
        eri_shell_block_obara_saika_value_and_grad(
            &mut transfer_engine,
            &shells[0],
            &shells[1],
            &shells[2],
            &shells[3],
            &mut transfer,
        );

        for integral in 0..length {
            assert!((vertical[integral].value - transfer[integral].value).abs() < 2.0e-12);
            for center in 0..4 {
                for axis in 0..3 {
                    assert!(
                        (vertical[integral].center_derivatives[center][axis]
                            - transfer[integral].center_derivatives[center][axis])
                            .abs()
                            < 3.0e-11,
                        "route mismatch for integral {integral}, center {center}, axis {axis}"
                    );
                }
            }
        }
    }

    #[test]
    fn contracted_gradient_obeys_eri_permutation_symmetry() {
        let centers = [
            [0.14, -0.26, 0.39],
            [0.82, 0.31, -0.17],
            [-0.51, 0.73, 0.08],
            [0.29, -0.62, 0.96],
        ];
        let [a, b, c, d] = contracted_aos(&centers);
        let original = eri_ao_quartet_hybrid_obara_saika_value_and_grad(
            &mut EriGradientEngine::new(),
            a,
            b,
            c,
            d,
        );
        let bra_swapped = eri_ao_quartet_hybrid_obara_saika_value_and_grad(
            &mut EriGradientEngine::new(),
            b,
            a,
            c,
            d,
        );
        let pairs_swapped = eri_ao_quartet_hybrid_obara_saika_value_and_grad(
            &mut EriGradientEngine::new(),
            c,
            d,
            a,
            b,
        );
        assert!((original.value - bra_swapped.value).abs() < 2.0e-12);
        assert!((original.value - pairs_swapped.value).abs() < 2.0e-12);

        for axis in 0..3 {
            assert!(
                (original.center_derivatives[0][axis] - bra_swapped.center_derivatives[1][axis])
                    .abs()
                    < 3.0e-11
            );
            assert!(
                (original.center_derivatives[1][axis] - bra_swapped.center_derivatives[0][axis])
                    .abs()
                    < 3.0e-11
            );
            assert!(
                (original.center_derivatives[2][axis] - bra_swapped.center_derivatives[2][axis])
                    .abs()
                    < 3.0e-11
            );
            assert!(
                (original.center_derivatives[3][axis] - bra_swapped.center_derivatives[3][axis])
                    .abs()
                    < 3.0e-11
            );
            for center in 0..4 {
                let swapped_center = (center + 2) % 4;
                assert!(
                    (original.center_derivatives[center][axis]
                        - pairs_swapped.center_derivatives[swapped_center][axis])
                        .abs()
                        < 3.0e-11
                );
            }
        }
    }
}
