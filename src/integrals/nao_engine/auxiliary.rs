//! On-site auxiliary basis generation and Coulomb-metric compression.
//!
//! Resolution of the identity fits every AO product onto atom-centered
//! auxiliary functions. For two AOs on the same centre the required auxiliary
//! space is generated directly from their products: the real-harmonic product
//! theorem supplies the angular channels, and the radial factor is
//!
//! ```text
//! phi_1 phi_2 = sum_{LM} G^{LM}_{12} xi_12(r)/r Y_LM,      xi_12 = u_1 u_2 / r.
//! ```
//!
//! That single power of `1/r` is the design document's flagged off-by-one: the
//! AO convention already carries `u/r` each, so the product carries `u_1u_2/r^2`
//! and the auxiliary convention `xi/r` absorbs one power back.
//!
//! # Why the raw products are compressed
//!
//! Every radial pair of every shell generates a candidate at every allowed `L`,
//! and those candidates are enormously linearly dependent. Compressing them in
//! the *Coulomb* metric, rather than the overlap metric, is what makes the
//! later global fit well conditioned, because the Coulomb metric is the metric
//! the fit is actually performed in.
//!
//! For same-centre functions the Coulomb metric is diagonal in `L` and `M`,
//!
//! ```text
//! (P|Q) = integral xi_P(r) q_Q(r) dr,
//! ```
//!
//! and is independent of `M` by rotational invariance. Compression is therefore
//! a set of small, independent eigenproblems, one per `L` per element, and the
//! retained vectors are shared by all `2L+1` components of that channel.
//!
//! This is only the *local* compression. The design document is explicit that
//! it does not make a global Cholesky safe: the molecular metric still needs
//! its own rank truncation.

use super::log_mesh::{lagrange_cubic, stencil};
use anyhow::{bail, Context, Result};
use ndarray::Array2;

use crate::numeric::linalg::{Backend, LinAlg};

use super::basis::SpeciesBasis;
use super::gaunt::allowed_angular_momenta;
use super::poisson::{integrate_on_log_mesh, RadialCoulomb};

/// Controls for generating one element's auxiliary set.
#[derive(Clone, Copy, Debug)]
pub struct AuxiliaryOptions {
    /// Innermost radius of the shared logarithmic mesh, in bohr.
    pub first_radius: f64,
    /// Number of logarithmic mesh points.
    pub mesh_points: usize,
    /// Optional cap on the auxiliary angular momentum.
    ///
    /// `None` keeps every formally allowed channel, which reaches
    /// `2 l_AO_max`. Capping is a convergence decision and should be justified
    /// by element- and method-specific data, not assumed.
    pub max_angular_momentum: Option<usize>,
    /// Raw candidates with a Coulomb norm below this are never considered.
    pub minimum_coulomb_norm: f64,
    /// Eigenvalues below this fraction of the largest are discarded.
    ///
    /// Looser is not safer. Near-redundant channels add conditioning noise
    /// rather than information, so relaxing this cut can make the energy
    /// *less* accurate while also making the run slower. Measured against the
    /// numerical-Gaussian oracle (error in Ha versus the analytic result):
    ///
    /// ```text
    /// cut     H2 (176 aux)   H2O (474 aux)   propenal (1571 aux)
    /// 1e-9      3.56e-7         2.33e-5           2.33e-4
    /// 1e-6      3.59e-7         1.24e-5           5.91e-5
    /// 1e-4      4.24e-7         5.50e-5           2.54e-5
    /// ```
    ///
    /// The optimum drifts with system size: a larger molecule carries more
    /// genuine redundancy and prefers a tighter cut, while water is degraded
    /// four-fold by 1e-4. 1e-6 is optimal or within noise of optimal at every
    /// size tested, and is 1.2 to 1.8 times faster than 1e-9 as well.
    pub local_relative_cut: f64,
}

impl Default for AuxiliaryOptions {
    fn default() -> Self {
        Self {
            first_radius: 1.0e-5,
            mesh_points: 900,
            max_angular_momentum: None,
            minimum_coulomb_norm: 1.0e-12,
            local_relative_cut: 1.0e-6,
        }
    }
}

/// One retained auxiliary radial channel, Coulomb-normalized.
#[derive(Clone, Debug, PartialEq)]
pub struct AuxiliaryChannel {
    pub angular_momentum: usize,
    /// `xi(r)` on the shared mesh.
    pub xi: Vec<f64>,
    /// Its Coulomb potential, from the radial Poisson solve.
    pub coulomb: RadialCoulomb,
    /// Innermost mesh radius, so the channel can interpolate standalone.
    first_radius: f64,
    /// Uniform spacing of `ln r`.
    log_step: f64,
    /// Outermost mesh radius; `xi` vanishes at and beyond it.
    r_cut: f64,
}

impl AuxiliaryChannel {
    /// Number of real components this channel contributes, `2L+1`.
    #[inline]
    pub fn component_count(&self) -> usize {
        2 * self.angular_momentum + 1
    }

    #[inline]
    pub fn r_cut(&self) -> f64 {
        self.r_cut
    }

    /// `xi(r)`, interpolated with the same cubic-in-`ln r` rule as the
    /// potential so the auxiliary function and its potential stay consistent.
    pub fn xi_at(&self, r: f64) -> f64 {
        self.xi_and_derivative(r).0
    }

    /// `xi(r)` together with `dxi/dr`, from the same interpolant.
    pub fn xi_and_derivative(&self, r: f64) -> (f64, f64) {
        if r >= self.r_cut {
            return (0.0, 0.0);
        }
        if r <= self.first_radius {
            return (self.xi[0], 0.0);
        }
        let (base, x) = stencil(r, self.first_radius, self.log_step, self.xi.len());
        let (value, d_dx) = lagrange_cubic(
            x,
            self.xi[base],
            self.xi[base + 1],
            self.xi[base + 2],
            self.xi[base + 3],
        );
        // x = ln(r / r0) / h, so dx/dr = 1 / (r h).
        (value, d_dx / (r * self.log_step))
    }

    pub fn radial_value(&self, r: f64) -> f64 {
        if r >= self.r_cut {
            return 0.0;
        }
        if r <= self.first_radius {
            return self.xi[0] / self.first_radius;
        }
        self.xi_at(r) / r
    }

    /// Radial factor of the auxiliary function's Coulomb potential.
    #[inline]
    pub fn radial_potential(&self, r: f64) -> f64 {
        self.coulomb.potential(r)
    }

    /// `d/dr` of [`Self::radial_value`].
    #[inline]
    pub fn radial_value_derivative(&self, r: f64) -> f64 {
        if r >= self.r_cut || r <= self.first_radius {
            return 0.0;
        }
        let (xi, dxi) = self.xi_and_derivative(r);
        dxi / r - xi / (r * r)
    }

    /// `d/dr` of [`Self::radial_potential`].
    #[inline]
    pub fn radial_potential_derivative(&self, r: f64) -> f64 {
        self.coulomb.potential_derivative(r)
    }
}

/// The auxiliary set of one element.
#[derive(Clone, Debug)]
pub struct SpeciesAuxiliary {
    pub element_z: u32,
    /// Shared logarithmic mesh for every channel.
    pub mesh: Vec<f64>,
    pub channels: Vec<AuxiliaryChannel>,
    /// Raw candidates considered before compression, for reporting.
    pub candidates_considered: usize,
}

impl SpeciesAuxiliary {
    /// Total auxiliary functions contributed by one atom of this element.
    pub fn function_count(&self) -> usize {
        self.channels
            .iter()
            .map(AuxiliaryChannel::component_count)
            .sum()
    }

    /// Retained channels of one angular momentum.
    pub fn channels_with(
        &self,
        angular_momentum: usize,
    ) -> impl Iterator<Item = &AuxiliaryChannel> {
        self.channels
            .iter()
            .filter(move |channel| channel.angular_momentum == angular_momentum)
    }
}

/// Generates and compresses the on-site auxiliary set for one element.
pub fn generate_species_auxiliary(
    species: &SpeciesBasis,
    options: &AuxiliaryOptions,
) -> Result<SpeciesAuxiliary> {
    if options.mesh_points < 16 {
        bail!("auxiliary generation needs at least sixteen mesh points");
    }
    if !(options.first_radius > 0.0) {
        bail!("auxiliary mesh needs a positive first radius");
    }
    if !(options.local_relative_cut > 0.0) {
        bail!("auxiliary local relative cut must be positive");
    }

    let outer = species.max_r_cut();
    if !(outer > options.first_radius) {
        bail!("species basis has no radial extent to build auxiliaries from");
    }
    let step = (outer / options.first_radius).ln() / (options.mesh_points - 1) as f64;
    let mesh: Vec<f64> = (0..options.mesh_points)
        .map(|index| options.first_radius * (index as f64 * step).exp())
        .collect();

    let linalg = LinAlg::new(Backend::Auto)
        .context("initializing linear algebra for auxiliary compression")?;

    let highest = options.max_angular_momentum.unwrap_or_else(|| {
        2 * species
            .shells
            .iter()
            .map(|s| s.angular_momentum())
            .max()
            .unwrap_or(0)
    });

    let mut channels = Vec::new();
    let mut candidates_considered = 0usize;

    for big_l in 0..=highest {
        // Every unique on-site radial pair whose angular momenta allow this L.
        let mut raw: Vec<Vec<f64>> = Vec::new();
        for (first, left) in species.shells.iter().enumerate() {
            for right in species.shells.iter().take(first + 1) {
                if !allowed_angular_momenta(left.angular_momentum(), right.angular_momentum())
                    .contains(&big_l)
                {
                    continue;
                }
                candidates_considered += 1;
                // xi = u_1 u_2 / r
                let xi: Vec<f64> = mesh
                    .iter()
                    .map(|&r| {
                        let (u_left, _) = left.radial.eval_u(r);
                        let (u_right, _) = right.radial.eval_u(r);
                        u_left * u_right / r
                    })
                    .collect();
                if xi.iter().all(|value| *value == 0.0) {
                    continue;
                }
                raw.push(xi);
            }
        }
        if raw.is_empty() {
            continue;
        }

        // Coulomb potential and self-norm of each raw candidate.
        let mut kept: Vec<(Vec<f64>, RadialCoulomb)> = Vec::new();
        for xi in raw {
            let coulomb = RadialCoulomb::solve(big_l, &mesh, &xi)
                .with_context(|| format!("radial Poisson for an L={big_l} candidate"))?;
            let potential: Vec<f64> = mesh.iter().map(|&r| coulomb.q(r) / r).collect();
            let norm = coulomb_inner_product(&mesh, &xi, &potential)?;
            if norm > options.minimum_coulomb_norm {
                kept.push((xi, coulomb));
            }
        }
        if kept.is_empty() {
            continue;
        }

        // Fixed-L on-site Coulomb metric, symmetrized against quadrature noise.
        let count = kept.len();
        let potentials: Vec<Vec<f64>> = kept
            .iter()
            .map(|(_, coulomb)| mesh.iter().map(|&r| coulomb.q(r) / r).collect())
            .collect();
        let mut metric = Array2::<f64>::zeros((count, count));
        for row in 0..count {
            for column in 0..=row {
                let forward = coulomb_inner_product(&mesh, &kept[row].0, &potentials[column])?;
                let reverse = coulomb_inner_product(&mesh, &kept[column].0, &potentials[row])?;
                let value = 0.5 * (forward + reverse);
                metric[(row, column)] = value;
                metric[(column, row)] = value;
            }
        }

        let (eigenvalues, eigenvectors) = linalg
            .eigh(&metric)
            .with_context(|| format!("diagonalizing the L={big_l} on-site Coulomb metric"))?;
        let largest = eigenvalues.iter().cloned().fold(0.0_f64, f64::max);
        if largest <= 0.0 {
            continue;
        }

        for (index, &eigenvalue) in eigenvalues.iter().enumerate() {
            if eigenvalue <= 0.0 || eigenvalue / largest < options.local_relative_cut {
                continue;
            }
            // Normalizing by sqrt(lambda) makes the retained set
            // Coulomb-orthonormal within this channel.
            let scale = eigenvalue.sqrt().recip();
            let mut xi = vec![0.0; mesh.len()];
            for (source, (candidate, _)) in kept.iter().enumerate() {
                let weight = eigenvectors[(source, index)] * scale;
                if weight == 0.0 {
                    continue;
                }
                for (target, value) in xi.iter_mut().zip(candidate) {
                    *target += weight * value;
                }
            }
            let coulomb = RadialCoulomb::solve(big_l, &mesh, &xi)
                .with_context(|| format!("radial Poisson for a retained L={big_l} channel"))?;
            channels.push(AuxiliaryChannel {
                angular_momentum: big_l,
                xi,
                coulomb,
                first_radius: options.first_radius,
                log_step: step,
                r_cut: outer,
            });
        }
    }

    if channels.is_empty() {
        bail!(
            "auxiliary generation retained no channels for Z={}",
            species.element_z
        );
    }

    Ok(SpeciesAuxiliary {
        element_z: species.element_z,
        mesh,
        channels,
        candidates_considered,
    })
}

/// `(P|Q) = integral xi_P(r) q_Q(r) dr` for same-centre, same-`L,M` functions.
///
/// `potential` is `q_Q(r)/r`, the radial factor of `Q`'s Coulomb potential, so
/// the integrand below restores the `q_Q` the metric formula asks for.
fn coulomb_inner_product(mesh: &[f64], xi: &[f64], potential: &[f64]) -> Result<f64> {
    let integrand: Vec<f64> = xi
        .iter()
        .zip(potential)
        .zip(mesh)
        .map(|((&x, &q), &r)| x * q * r)
        .collect();
    integrate_on_log_mesh(mesh, &integrand)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::integrals::nao_engine::numerical_gaussian::{
        species_from_gaussian_shells, GaussianShellSpec, TabulationOptions,
    };

    fn shell(
        angular_momentum: usize,
        exponents: &[f64],
        coefficients: &[f64],
    ) -> GaussianShellSpec {
        GaussianShellSpec {
            angular_momentum,
            exponents: exponents.to_vec(),
            coefficients: coefficients.to_vec(),
        }
    }

    fn hydrogen_s() -> Arc<SpeciesBasis> {
        species_from_gaussian_shells(
            1,
            "test-H",
            &[shell(
                0,
                &[3.42525091, 0.62391373, 0.16885540],
                &[0.15432897, 0.53532814, 0.44463454],
            )],
            &TabulationOptions::default(),
        )
        .unwrap()
    }

    fn carbon_sp() -> Arc<SpeciesBasis> {
        species_from_gaussian_shells(
            6,
            "test-C",
            &[
                shell(
                    0,
                    &[71.616837, 13.045096, 3.5305122],
                    &[0.15432897, 0.53532814, 0.44463454],
                ),
                shell(
                    0,
                    &[2.9412494, 0.6834831, 0.2222899],
                    &[-0.09996723, 0.39951283, 0.70011547],
                ),
                shell(
                    1,
                    &[2.9412494, 0.6834831, 0.2222899],
                    &[0.15591627, 0.60768372, 0.39195739],
                ),
            ],
            &TabulationOptions::default(),
        )
        .unwrap()
    }

    #[test]
    fn an_s_only_species_produces_only_monopole_channels() {
        let auxiliary =
            generate_species_auxiliary(&hydrogen_s(), &AuxiliaryOptions::default()).unwrap();
        assert!(!auxiliary.channels.is_empty());
        assert!(auxiliary
            .channels
            .iter()
            .all(|channel| channel.angular_momentum == 0));
        // One s shell gives exactly one product, so one retained channel.
        assert_eq!(auxiliary.function_count(), 1);
    }

    #[test]
    fn an_sp_species_reaches_the_full_product_angular_momentum() {
        let auxiliary =
            generate_species_auxiliary(&carbon_sp(), &AuxiliaryOptions::default()).unwrap();
        // s*s and p*p give L=0, s*p gives L=1, p*p also gives L=2.
        for expected in [0usize, 1, 2] {
            assert!(
                auxiliary.channels_with(expected).next().is_some(),
                "no L={expected} channel was generated"
            );
        }
        assert!(auxiliary.channels.iter().all(|c| c.angular_momentum <= 2));
    }

    #[test]
    fn retained_channels_are_coulomb_orthonormal_within_each_angular_momentum() {
        let auxiliary =
            generate_species_auxiliary(&carbon_sp(), &AuxiliaryOptions::default()).unwrap();
        let mesh = &auxiliary.mesh;
        for angular_momentum in 0..=2usize {
            let channels: Vec<&AuxiliaryChannel> =
                auxiliary.channels_with(angular_momentum).collect();
            for (row, left) in channels.iter().enumerate() {
                for (column, right) in channels.iter().enumerate() {
                    let potential: Vec<f64> =
                        mesh.iter().map(|&r| right.coulomb.q(r) / r).collect();
                    let value = coulomb_inner_product(mesh, &left.xi, &potential).unwrap();
                    let expected = if row == column { 1.0 } else { 0.0 };
                    assert!(
                        (value - expected).abs() < 1.0e-6,
                        "L={angular_momentum} ({row}|{column}) = {value}, expected {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn compression_discards_the_linear_dependence_it_is_meant_to() {
        // Duplicating a shell doubles the raw candidates but must not add any
        // retained channel, because the extra products are exactly dependent.
        let single = hydrogen_s();
        let duplicated = Arc::new(
            SpeciesBasis::new(
                1,
                "duplicate",
                vec![single.shells[0].clone(), single.shells[0].clone()],
            )
            .unwrap(),
        );

        let options = AuxiliaryOptions::default();
        let lean = generate_species_auxiliary(&single, &options).unwrap();
        let redundant = generate_species_auxiliary(&duplicated, &options).unwrap();

        assert!(redundant.candidates_considered > lean.candidates_considered);
        assert_eq!(
            redundant.function_count(),
            lean.function_count(),
            "redundant products survived compression"
        );
    }

    #[test]
    fn a_tighter_cut_never_retains_more_channels() {
        let species = carbon_sp();
        let loose = generate_species_auxiliary(
            &species,
            &AuxiliaryOptions {
                local_relative_cut: 1.0e-12,
                ..AuxiliaryOptions::default()
            },
        )
        .unwrap();
        let tight = generate_species_auxiliary(
            &species,
            &AuxiliaryOptions {
                local_relative_cut: 1.0e-4,
                ..AuxiliaryOptions::default()
            },
        )
        .unwrap();
        assert!(tight.function_count() <= loose.function_count());
    }

    #[test]
    fn capping_the_angular_momentum_removes_the_high_channels() {
        let species = carbon_sp();
        let capped = generate_species_auxiliary(
            &species,
            &AuxiliaryOptions {
                max_angular_momentum: Some(1),
                ..AuxiliaryOptions::default()
            },
        )
        .unwrap();
        assert!(capped.channels.iter().all(|c| c.angular_momentum <= 1));
        assert!(capped.channels_with(2).next().is_none());
    }

    #[test]
    fn every_retained_channel_has_a_finite_potential_everywhere() {
        let auxiliary =
            generate_species_auxiliary(&carbon_sp(), &AuxiliaryOptions::default()).unwrap();
        for channel in &auxiliary.channels {
            for &r in &[0.0, 1.0e-9, 0.01, 0.5, 3.0, 20.0, 500.0] {
                assert!(
                    channel.coulomb.potential(r).is_finite(),
                    "L={} potential not finite at {r}",
                    channel.angular_momentum
                );
            }
        }
    }

    #[test]
    fn rejects_degenerate_options() {
        let species = hydrogen_s();
        assert!(generate_species_auxiliary(
            &species,
            &AuxiliaryOptions {
                mesh_points: 4,
                ..AuxiliaryOptions::default()
            }
        )
        .is_err());
        assert!(generate_species_auxiliary(
            &species,
            &AuxiliaryOptions {
                first_radius: 0.0,
                ..AuxiliaryOptions::default()
            }
        )
        .is_err());
    }

    #[test]
    fn auxiliary_radial_derivatives_match_finite_differences() {
        // Both the function and its Coulomb potential are differentiated
        // through the same log-mesh interpolant that produced their values,
        // so the check is tight rather than merely indicative.
        let z = 8u32;
        let options =
            crate::integrals::nao_engine::generation::minimal_basis::GenerationOptions::for_element(
                z,
            );
        let generated =
            crate::integrals::nao_engine::generation::minimal_basis::minimal_species_basis(
                z, &options,
            )
            .unwrap();
        let species =
            generate_species_auxiliary(&generated.basis, &AuxiliaryOptions::default()).unwrap();

        let step = 1.0e-6;
        let mut worst_value: f64 = 0.0;
        let mut worst_potential: f64 = 0.0;
        for channel in &species.channels {
            let cut = channel.r_cut;
            for probe in 1..80 {
                let r = 0.05 + probe as f64 * 0.05;
                if r + step >= cut * 0.98 {
                    break;
                }
                let numeric_value = (channel.radial_value(r + step)
                    - channel.radial_value(r - step))
                    / (2.0 * step);
                worst_value =
                    worst_value.max((numeric_value - channel.radial_value_derivative(r)).abs());

                let numeric_potential = (channel.radial_potential(r + step)
                    - channel.radial_potential(r - step))
                    / (2.0 * step);
                worst_potential = worst_potential
                    .max((numeric_potential - channel.radial_potential_derivative(r)).abs());
            }
        }
        assert!(
            worst_value < 1.0e-5,
            "radial value derivative {worst_value:.3e}"
        );
        assert!(
            worst_potential < 1.0e-5,
            "radial potential derivative {worst_potential:.3e}"
        );
    }
}
