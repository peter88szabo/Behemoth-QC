//! Energy-only electron-repulsion integrals over pure real spherical Gaussians.
//!
//! This module is deliberately separate from every Cartesian ERI engine. It
//! obtains a normalized Cartesian shell block from the unchanged Obara-Saika
//! or hybrid engine and transforms the four shell indices with the normalized
//! Schlegel coefficients. Energy-only calls retain ordinary scalar scratch and
//! never enter the derivative machinery.

use crate::integrals::cartesian_to_spherical::{
    n_spherical, transform_four_index_energy, AdaptiveSphericalScratch,
};
use crate::integrals::eri_obara_saika::{
    hybrid, n_cart, KetRoute, OsEngine, OsShell, PreparedOsShellPair,
};

/// Cartesian backend used before the pure spherical shell transformation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SphericalEriAlgorithm {
    /// Unmodified general Obara-Saika Head-Gordon-Pople shell engine.
    ObaraSaika,

    /// Explicit low-angular-momentum kernels with general Obara-Saika fallback.
    #[default]
    HybridObaraSaika,
}

impl SphericalEriAlgorithm {
    /// Human-readable algorithm name for calculation diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::ObaraSaika => "Spherical Obara-Saika HGP",
            Self::HybridObaraSaika => "Spherical hybrid explicit low-L / Obara-Saika",
        }
    }
}

/// Required length of one pure spherical shell-quartet block.
#[inline]
pub const fn spherical_eri_block_len(angular: [usize; 4]) -> usize {
    n_spherical(angular[0])
        * n_spherical(angular[1])
        * n_spherical(angular[2])
        * n_spherical(angular[3])
}

/// Reusable energy-only engine for pure spherical ERI shell blocks.
///
/// The Cartesian block and both transformation intermediates grow only when a
/// larger shell quartet is encountered. Repeated molecular builds therefore
/// perform no allocation in the ordinary steady-state path.
#[derive(Clone, Debug, Default)]
pub struct SphericalEriEngine {
    cartesian_engine: OsEngine,
    cartesian_block: Vec<f64>,
    transform_scratch: AdaptiveSphericalScratch<f64>,
}

impl SphericalEriEngine {
    /// Creates an empty reusable spherical ERI engine.
    pub fn new() -> Self {
        Self::default()
    }

    /// Selects the ket recurrence route of the unchanged Cartesian fallback.
    pub fn set_ket_route(&mut self, route: KetRoute) {
        self.cartesian_engine.route = route;
    }

    /// Evaluates one shell block with locally prepared primitive shell pairs.
    ///
    /// Output layout is a, b, c, d with d contiguous. Its required length is
    /// nsph(la) times nsph(lb) times nsph(lc) times nsph(ld).
    pub fn eri_shell_block(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        algorithm: SphericalEriAlgorithm,
        output: &mut [f64],
    ) {
        let bra_pairs = PreparedOsShellPair::from_shells(a, b);
        let ket_pairs = PreparedOsShellPair::from_shells(c, d);
        self.eri_shell_block_prepared(a, b, c, d, &bra_pairs, &ket_pairs, 0.0, algorithm, output);
    }

    /// Evaluates one shell block using reusable primitive-pair data.
    ///
    /// The primitive tolerance has the same meaning as in the Cartesian
    /// Obara-Saika engine. A zero value disables primitive screening.
    #[allow(clippy::too_many_arguments)]
    pub fn eri_shell_block_prepared(
        &mut self,
        a: &OsShell,
        b: &OsShell,
        c: &OsShell,
        d: &OsShell,
        bra_pairs: &PreparedOsShellPair,
        ket_pairs: &PreparedOsShellPair,
        primitive_tolerance: f64,
        algorithm: SphericalEriAlgorithm,
        output: &mut [f64],
    ) {
        let angular = [a.l, b.l, c.l, d.l];
        assert_eq!(output.len(), spherical_eri_block_len(angular));

        let identity_transform = angular.iter().all(|&l| l <= 1);
        let cartesian_length = n_cart(a.l) * n_cart(b.l) * n_cart(c.l) * n_cart(d.l);
        if !identity_transform && self.cartesian_block.len() < cartesian_length {
            self.cartesian_block.resize(cartesian_length, 0.0);
        }
        // Normalized s/p functions already have the spherical ordering. Write
        // those energy blocks directly to caller storage, without a copy.
        let cartesian = if identity_transform {
            &mut *output
        } else {
            &mut self.cartesian_block[..cartesian_length]
        };

        let coverage_start = hybrid::energy_kernel_coverage_enabled().then(std::time::Instant::now);
        let used_explicit_kernel = algorithm == SphericalEriAlgorithm::HybridObaraSaika
            && hybrid::try_eri_shell_block_prepared_screened(
                a,
                b,
                c,
                d,
                bra_pairs,
                ket_pairs,
                primitive_tolerance,
                cartesian,
            );
        if !used_explicit_kernel {
            self.cartesian_engine.eri_shell_block_prepared_screened(
                a,
                b,
                c,
                d,
                bra_pairs,
                ket_pairs,
                primitive_tolerance,
                cartesian,
            );
        }
        if let Some(start) = coverage_start {
            let elapsed = start.elapsed().as_nanos().min(u64::MAX as u128) as u64;
            let primitive_quartets =
                bra_pairs.primitive_pair_count() * ket_pairs.primitive_pair_count();
            hybrid::record_energy_kernel_measurement(angular, primitive_quartets, elapsed);
        }

        if !identity_transform {
            transform_four_index_energy(
                angular,
                &self.cartesian_block[..cartesian_length],
                &mut self.transform_scratch,
                output,
            );
        }
    }
}

/// Evaluates one pure spherical shell block with general Obara-Saika.
pub fn eri_shell_block_spherical_obara_saika(
    engine: &mut SphericalEriEngine,
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    output: &mut [f64],
) {
    engine.eri_shell_block(a, b, c, d, SphericalEriAlgorithm::ObaraSaika, output);
}

/// Evaluates one pure spherical shell block with the hybrid Cartesian backend.
pub fn eri_shell_block_spherical_hybrid_obara_saika(
    engine: &mut SphericalEriEngine,
    a: &OsShell,
    b: &OsShell,
    c: &OsShell,
    d: &OsShell,
    output: &mut [f64],
) {
    engine.eri_shell_block(a, b, c, d, SphericalEriAlgorithm::HybridObaraSaika, output);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::integrals::eri_mcmurchie::ContractedGaussian;
    use crate::integrals::eri_obara_saika::{os_shell_from_normalized_ao, OsEngine};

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

    #[test]
    fn s_and_p_shell_block_is_identical_to_cartesian_backend() {
        let a = shell(&[0.0, 0.1, -0.2], 1);
        let b = shell(&[0.4, -0.3, 0.7], 0);
        let c = shell(&[-0.5, 0.2, 0.3], 1);
        let d = shell(&[0.8, 0.4, -0.1], 0);
        let mut cartesian = vec![0.0; 9];
        OsEngine::new().eri_shell_block(&a, &b, &c, &d, &mut cartesian);

        let mut spherical = vec![0.0; 9];
        eri_shell_block_spherical_obara_saika(
            &mut SphericalEriEngine::new(),
            &a,
            &b,
            &c,
            &d,
            &mut spherical,
        );
        assert_eq!(spherical, cartesian);
    }

    #[test]
    fn pure_and_hybrid_spherical_blocks_agree() {
        let a = shell(&[0.0, 0.1, -0.2], 2);
        let b = shell(&[0.4, -0.3, 0.7], 1);
        let c = shell(&[-0.5, 0.2, 0.3], 2);
        let d = shell(&[0.8, 0.4, -0.1], 0);
        let length = spherical_eri_block_len([2, 1, 2, 0]);
        let mut pure = vec![0.0; length];
        let mut hybrid = vec![0.0; length];
        let mut pure_engine = SphericalEriEngine::new();
        let mut hybrid_engine = SphericalEriEngine::new();
        pure_engine.eri_shell_block(&a, &b, &c, &d, SphericalEriAlgorithm::ObaraSaika, &mut pure);
        hybrid_engine.eri_shell_block(
            &a,
            &b,
            &c,
            &d,
            SphericalEriAlgorithm::HybridObaraSaika,
            &mut hybrid,
        );

        for (index, (&value, &reference)) in hybrid.iter().zip(&pure).enumerate() {
            let tolerance = 2.0e-12 * reference.abs().max(1.0);
            assert!(
                (value - reference).abs() <= tolerance,
                "spherical component {index}: hybrid {value:.16e}, pure {reference:.16e}"
            );
        }
    }

    #[test]
    fn spherical_shell_block_obeys_pair_exchange_symmetry() {
        let a = shell(&[0.0, 0.1, -0.2], 2);
        let b = shell(&[0.4, -0.3, 0.7], 1);
        let c = shell(&[-0.5, 0.2, 0.3], 2);
        let d = shell(&[0.8, 0.4, -0.1], 0);
        let na = n_spherical(a.l);
        let nb = n_spherical(b.l);
        let nc = n_spherical(c.l);
        let nd = n_spherical(d.l);
        let mut original = vec![0.0; na * nb * nc * nd];
        let mut exchanged = vec![0.0; nc * nd * na * nb];
        let mut engine = SphericalEriEngine::new();
        engine.eri_shell_block(
            &a,
            &b,
            &c,
            &d,
            SphericalEriAlgorithm::HybridObaraSaika,
            &mut original,
        );
        engine.eri_shell_block(
            &c,
            &d,
            &a,
            &b,
            SphericalEriAlgorithm::HybridObaraSaika,
            &mut exchanged,
        );

        for ia in 0..na {
            for ib in 0..nb {
                for ic in 0..nc {
                    for id in 0..nd {
                        let left = original[((ia * nb + ib) * nc + ic) * nd + id];
                        let right = exchanged[((ic * nd + id) * na + ia) * nb + ib];
                        let tolerance = 3.0e-12 * left.abs().max(1.0);
                        assert!((left - right).abs() <= tolerance);
                    }
                }
            }
        }
    }

    #[test]
    fn spherical_d_p_d_s_block_matches_reference() {
        // Fixed values for one normalized primitive on each of four centres.
        // This comparison
        // simultaneously checks normalization, Cartesian component order,
        // real-spherical order, phases, and all four transformed indices.
        let a = single_primitive_shell(&[0.0, 0.1, -0.2], 2, 1.31);
        let b = single_primitive_shell(&[0.4, -0.3, 0.7], 1, 0.83);
        let c = single_primitive_shell(&[-0.5, 0.2, 0.3], 2, 0.59);
        let d = single_primitive_shell(&[0.8, 0.4, -0.1], 0, 1.07);
        let mut values = vec![0.0; spherical_eri_block_len([2, 1, 2, 0])];
        SphericalEriEngine::new().eri_shell_block(
            &a,
            &b,
            &c,
            &d,
            SphericalEriAlgorithm::HybridObaraSaika,
            &mut values,
        );

        let references: [(usize, f64); 8] = [
            (0, 1.745_911_927_926_319_4e-2),
            (1, -4.762_906_586_573_344e-3),
            (2, 1.673_800_583_588_889_3e-2),
            (7, -4.661_769_199_362_211e-2),
            (17, -6.097_715_910_374_633e-3),
            (37, -2.215_235_285_301_988_4e-2),
            (62, -4.894_331_131_302_956_4e-2),
            (74, -4.237_391_570_099_498e-2),
        ];
        for (index, reference) in references {
            let tolerance = 3.0e-12 * reference.abs().max(1.0);
            assert!(
                (values[index] - reference).abs() <= tolerance,
                "spherical component {index}: computed {:.16e}, reference {reference:.16e}",
                values[index]
            );
        }
    }
}
