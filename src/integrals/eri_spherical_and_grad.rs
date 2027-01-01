//! Fused ERI values and centre derivatives over pure real spherical Gaussians.
//!
//! The unchanged Cartesian derivative engine evaluates each ERI value and its
//! independent centre derivatives together. Because the Schlegel coefficients
//! are independent of nuclear coordinates, this module applies the same
//! four-index transformation to every fused value-and-gradient object. No
//! separate energy ERI calculation is performed during a gradient request.

use crate::integrals::cartesian_to_spherical::{
    n_spherical, transform_four_index, transform_four_index_adaptive, AdaptiveSphericalScratch,
    FourIndexSphericalScratch,
};
use crate::integrals::eri_gradient::EriValueAndGradient;
use crate::integrals::eri_gradient::{EriJet, PreparedGradientShellPair};
use crate::integrals::eri_obara_saika::{n_cart, KetRoute, OsShell};
use crate::integrals::eri_obara_saika_and_grad::{
    eri_shell_block_hybrid_obara_saika_value_and_grad, eri_shell_block_obara_saika_value_and_grad,
    EriGradientEngine,
};
use crate::integrals::eri_spherical::{spherical_eri_block_len, SphericalEriAlgorithm};

/// Reusable fused value-and-gradient engine for pure spherical ERI blocks.
#[derive(Clone, Debug, Default)]
pub struct SphericalEriGradientEngine {
    cartesian_engine: EriGradientEngine,
    cartesian_block: Vec<EriValueAndGradient>,
    transform_scratch: AdaptiveSphericalScratch<EriValueAndGradient>,
    spherical_jets: Vec<EriJet>,
    jet_transform_scratch: AdaptiveSphericalScratch<EriJet>,
}

impl SphericalEriGradientEngine {
    /// Creates an empty reusable spherical derivative engine.
    pub fn new() -> Self {
        Self::default()
    }

    /// Selects the ket recurrence route of the unchanged Cartesian fallback.
    pub fn set_ket_route(&mut self, route: KetRoute) {
        self.cartesian_engine.set_ket_route(route);
    }

    /// Evaluates a spherical derivative block from molecularly cached pairs.
    ///
    /// The returned compact jets carry the value and the nine independent
    /// centre derivatives. The fourth centre follows from translation and is
    /// restored only while the molecular gradient is accumulated.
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
        let angular = [a.l, b.l, c.l, d.l];
        let spherical_length = spherical_eri_block_len(angular);
        if self.spherical_jets.len() < spherical_length {
            self.spherical_jets.resize(spherical_length, EriJet::ZERO);
        }
        let cartesian = self.cartesian_engine.evaluate_prepared_gradient_jets(
            a,
            b,
            c,
            d,
            bra_pairs,
            ket_pairs,
            primitive_tolerance,
            use_hybrid,
        );
        transform_four_index_adaptive(
            angular,
            cartesian,
            &mut self.jet_transform_scratch,
            &mut self.spherical_jets[..spherical_length],
        );
        &self.spherical_jets[..spherical_length]
    }

    /// Evaluates one pure spherical shell block and all four centre derivatives.
    ///
    /// Output layout is a, b, c, d with d contiguous. The fourth centre is
    /// restored from translational invariance by the Cartesian fused engine
    /// before the geometry-independent spherical transformation.
    pub fn eri_shell_block_value_and_grad(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        algorithm: SphericalEriAlgorithm,
        output: &mut [EriValueAndGradient],
    ) {
        let angular = [a.l, b.l, c.l, d.l];
        assert_eq!(output.len(), spherical_eri_block_len(angular));

        let cartesian_length = n_cart(a.l) * n_cart(b.l) * n_cart(c.l) * n_cart(d.l);
        if self.cartesian_block.len() < cartesian_length {
            self.cartesian_block
                .resize(cartesian_length, EriValueAndGradient::default());
        }
        let cartesian = &mut self.cartesian_block[..cartesian_length];

        match algorithm {
            SphericalEriAlgorithm::ObaraSaika => {
                eri_shell_block_obara_saika_value_and_grad(
                    &mut self.cartesian_engine,
                    a,
                    b,
                    c,
                    d,
                    cartesian,
                );
            }
            SphericalEriAlgorithm::HybridObaraSaika => {
                eri_shell_block_hybrid_obara_saika_value_and_grad(
                    &mut self.cartesian_engine,
                    a,
                    b,
                    c,
                    d,
                    cartesian,
                );
            }
        }

        transform_four_index_adaptive(angular, cartesian, &mut self.transform_scratch, output);
    }
}

/// Transforms an already evaluated Cartesian fused ERI derivative shell block.
///
/// Repeated calculations should use SphericalEriGradientEngine to retain
/// intermediate buffers between shell quartets.
pub fn cartesian_eri_gradient_block_to_spherical(
    angular: [usize; 4],
    cartesian: &[EriValueAndGradient],
    spherical: &mut [EriValueAndGradient],
) {
    let mut scratch = FourIndexSphericalScratch::default();
    transform_four_index(angular, cartesian, &mut scratch, spherical);
}

/// Evaluates one pure spherical derivative block with general Obara-Saika.
pub fn eri_shell_block_spherical_obara_saika_value_and_grad(
    engine: &mut SphericalEriGradientEngine,
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    output: &mut [EriValueAndGradient],
) {
    engine.eri_shell_block_value_and_grad(a, b, c, d, SphericalEriAlgorithm::ObaraSaika, output);
}

/// Evaluates one pure spherical derivative block with the hybrid backend.
pub fn eri_shell_block_spherical_hybrid_obara_saika_value_and_grad(
    engine: &mut SphericalEriGradientEngine,
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    output: &mut [EriValueAndGradient],
) {
    engine.eri_shell_block_value_and_grad(
        a,
        b,
        c,
        d,
        SphericalEriAlgorithm::HybridObaraSaika,
        output,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::eri_mcmurchie::ContractedGaussian;
    use crate::integrals::eri_obara_saika::{os_shell_from_normalized_ao, OsShell};
    use crate::integrals::eri_spherical::SphericalEriEngine;

    fn shell(center: &[f64; 3], angular_momentum: usize) -> OsShell {
        let angular = [angular_momentum as isize, 0, 0];
        let exponents = [1.31, 0.47];
        let coefficients = [0.43, 0.71];
        os_shell_from_normalized_ao(ContractedGaussian::new(
            center,
            &angular,
            &exponents,
            &coefficients,
        ))
    }

    fn single_primitive_shell(
        center: &[f64; 3],
        angular_momentum: usize,
        exponent: f64,
    ) -> OsShell {
        let angular = [angular_momentum as isize, 0, 0];
        let exponents = [exponent];
        let coefficients = [1.0];
        os_shell_from_normalized_ao(ContractedGaussian::new(
            center,
            &angular,
            &exponents,
            &coefficients,
        ))
    }

    fn selected_index() -> usize {
        let [nb, nc, nd] = [n_spherical(1), n_spherical(2), n_spherical(0)];
        ((4 * nb + 1) * nc + 2) * nd
    }

    fn selected_energy(centers: &[[f64; 3]; 4]) -> f64 {
        let a = shell(&centers[0], 2);
        let b = shell(&centers[1], 1);
        let c = shell(&centers[2], 2);
        let d = shell(&centers[3], 0);
        let mut values = vec![0.0; spherical_eri_block_len([2, 1, 2, 0])];
        SphericalEriEngine::new().eri_shell_block(
            &a,
            &b,
            &c,
            &d,
            SphericalEriAlgorithm::HybridObaraSaika,
            &mut values,
        );
        values[selected_index()]
    }

    #[test]
    fn fused_spherical_value_matches_energy_only_engine() {
        let centers = [
            [0.0, 0.1, -0.2],
            [0.4, -0.3, 0.7],
            [-0.5, 0.2, 0.3],
            [0.8, 0.4, -0.1],
        ];
        let a = shell(&centers[0], 2);
        let b = shell(&centers[1], 1);
        let c = shell(&centers[2], 2);
        let d = shell(&centers[3], 0);
        let mut values =
            vec![EriValueAndGradient::default(); spherical_eri_block_len([2, 1, 2, 0])];
        SphericalEriGradientEngine::new().eri_shell_block_value_and_grad(
            &a,
            &b,
            &c,
            &d,
            SphericalEriAlgorithm::HybridObaraSaika,
            &mut values,
        );

        let fused = values[selected_index()];
        let energy = selected_energy(&centers);
        assert!((fused.value - energy).abs() < 2.0e-12);
        for axis in 0..3 {
            let sum: f64 = fused
                .center_derivatives
                .iter()
                .map(|derivative| derivative[axis])
                .sum();
            assert!(sum.abs() < 2.0e-14);
        }
    }

    #[test]
    fn spherical_center_derivative_matches_energy_finite_difference() {
        let centers = [
            [0.0, 0.1, -0.2],
            [0.4, -0.3, 0.7],
            [-0.5, 0.2, 0.3],
            [0.8, 0.4, -0.1],
        ];
        let a = shell(&centers[0], 2);
        let b = shell(&centers[1], 1);
        let c = shell(&centers[2], 2);
        let d = shell(&centers[3], 0);
        let mut values =
            vec![EriValueAndGradient::default(); spherical_eri_block_len([2, 1, 2, 0])];
        SphericalEriGradientEngine::new().eri_shell_block_value_and_grad(
            &a,
            &b,
            &c,
            &d,
            SphericalEriAlgorithm::HybridObaraSaika,
            &mut values,
        );
        let analytical = values[selected_index()].center_derivatives[0][0];

        let step = 2.0e-5;
        let mut plus = centers;
        let mut minus = centers;
        plus[0][0] += step;
        minus[0][0] -= step;
        let finite_difference = (selected_energy(&plus) - selected_energy(&minus)) / (2.0 * step);
        let tolerance = 2.0e-7 * analytical.abs().max(1.0);
        assert!(
            (analytical - finite_difference).abs() <= tolerance,
            "spherical derivative {analytical:.16e}, finite difference {finite_difference:.16e}"
        );
    }

    #[test]
    fn spherical_center_derivative_matches_reference_finite_difference() {
        // Fixed reference for component 74 of the same normalized d-p-d-s
        // primitive quartet used by the energy validation. The reference uses
        // a symmetric 1.0e-5 bohr displacement of the first centre's x coordinate.
        let a = single_primitive_shell(&[0.0, 0.1, -0.2], 2, 1.31);
        let b = single_primitive_shell(&[0.4, -0.3, 0.7], 1, 0.83);
        let c = single_primitive_shell(&[-0.5, 0.2, 0.3], 2, 0.59);
        let d = single_primitive_shell(&[0.8, 0.4, -0.1], 0, 1.07);
        let mut values =
            vec![EriValueAndGradient::default(); spherical_eri_block_len([2, 1, 2, 0])];
        SphericalEriGradientEngine::new().eri_shell_block_value_and_grad(
            &a,
            &b,
            &c,
            &d,
            SphericalEriAlgorithm::HybridObaraSaika,
            &mut values,
        );

        let behemoth = values[74].center_derivatives[0][0];
        let reference = 1.140_946_833_025_346_8e-1;
        assert!(
            (behemoth - reference).abs() < 3.0e-9,
            "spherical derivative {behemoth:.16e}, reference {reference:.16e}"
        );
    }
}
