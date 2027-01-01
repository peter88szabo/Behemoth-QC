//! Contracted spherical Gaussians tabulated as numerical radial functions.
//!
//! This is the engine's strongest validation tool and its bootstrap basis
//! source. Behemoth already integrates Gaussians analytically, so tabulating a
//! Gaussian as an NAO and pushing it through the ordinary spline, screening,
//! grid, and quadrature path lets the two backends be compared on
//! *mathematically identical functions*. Any disagreement is then a quadrature
//! or interpolation error, not a basis-set difference.
//!
//! # Normalization
//!
//! Behemoth stores contraction coefficients that multiply *normalized*
//! primitives, and its Cartesian-to-spherical transform maps normalized
//! Cartesian Gaussians onto normalized spherical Gaussians. A normalized
//! spherical primitive is
//!
//! ```text
//! phi = N(alpha, l) r^l Y_lm,     N^2 = 2 (2 alpha)^(l + 3/2) / Gamma(l + 3/2),
//! ```
//!
//! so the contracted reduced radial function is
//!
//! ```text
//! u(r) = r^(l+1) sum_p c_p N(alpha_p, l) exp(-alpha_p r^2).
//! ```
//!
//! # Cutoff
//!
//! A Gaussian never reaches zero, so tabulating one as a confined NAO always
//! truncates a tail. [`cutoff_for_tolerance`] returns a radius beyond which the
//! orbital magnitude is below a requested threshold, which makes the truncation
//! a controlled, reportable error rather than a hidden one.

use std::f64::consts::PI;
use std::sync::Arc;

use anyhow::{bail, Result};

use super::basis::{NaoShell, SpeciesBasis};
use super::radial::RadialSpline;

/// Normalization of one spherical Gaussian primitive `r^l exp(-alpha r^2)`.
pub fn spherical_primitive_normalization(alpha: f64, angular_momentum: usize) -> f64 {
    // Gamma(l + 3/2) = (2l+1)!! / 2^(l+1) * sqrt(pi)
    let double_factorial = odd_double_factorial(2 * angular_momentum + 1);
    let gamma = double_factorial / 2f64.powi(angular_momentum as i32 + 1) * PI.sqrt();
    let numerator = 2.0 * (2.0 * alpha).powf(angular_momentum as f64 + 1.5);
    (numerator / gamma).sqrt()
}

/// `(2k+1)!!` for the odd double factorial, with `(-1)!! = 1`.
fn odd_double_factorial(n: usize) -> f64 {
    let mut value = 1.0;
    let mut k = n;
    while k > 1 {
        value *= k as f64;
        k -= 2;
    }
    value
}

/// Value of the reduced radial function of a contracted spherical Gaussian.
pub fn contracted_u(
    angular_momentum: usize,
    exponents: &[f64],
    coefficients: &[f64],
    r: f64,
) -> f64 {
    let mut radial = 0.0;
    for (&alpha, &coefficient) in exponents.iter().zip(coefficients) {
        radial += coefficient
            * spherical_primitive_normalization(alpha, angular_momentum)
            * (-alpha * r * r).exp();
    }
    radial * r.powi(angular_momentum as i32 + 1)
}

/// Exact `du/dr` of a contracted spherical Gaussian.
///
/// Differentiating `u = r^(l+1) sum_p c_p N_p exp(-alpha_p r^2)` gives
///
/// ```text
/// du/dr = r^l sum_p c_p N_p exp(-alpha_p r^2) [ (l+1) - 2 alpha_p r^2 ].
/// ```
///
/// Supplying this to the spline instead of finite-differencing the knots is
/// what keeps kinetic energy off the interpolation error floor.
pub fn contracted_du(
    angular_momentum: usize,
    exponents: &[f64],
    coefficients: &[f64],
    r: f64,
) -> f64 {
    let l = angular_momentum as f64;
    let mut radial = 0.0;
    for (&alpha, &coefficient) in exponents.iter().zip(coefficients) {
        radial += coefficient
            * spherical_primitive_normalization(alpha, angular_momentum)
            * (-alpha * r * r).exp()
            * ((l + 1.0) - 2.0 * alpha * r * r);
    }
    radial * r.powi(angular_momentum as i32)
}

/// Radius beyond which `|phi|` is below `tolerance` for every component.
///
/// Uses the most diffuse primitive, the largest coefficient magnitude, and the
/// bound `|Y_lm| <= sqrt((2l+1)/(4 pi))`, so the returned radius is
/// conservative.
pub fn cutoff_for_tolerance(
    angular_momentum: usize,
    exponents: &[f64],
    coefficients: &[f64],
    tolerance: f64,
) -> Result<f64> {
    if exponents.is_empty() || exponents.len() != coefficients.len() {
        bail!("contracted Gaussian needs matching, non-empty exponents and coefficients");
    }
    if !(tolerance > 0.0) {
        bail!("cutoff tolerance must be positive");
    }
    let harmonic_bound = ((2 * angular_momentum + 1) as f64 / (4.0 * PI)).sqrt();

    let mut cutoff: f64 = 1.0;
    for (&alpha, &coefficient) in exponents.iter().zip(coefficients) {
        if coefficient == 0.0 {
            continue;
        }
        let scale = coefficient.abs()
            * spherical_primitive_normalization(alpha, angular_momentum)
            * harmonic_bound;
        // Solve scale * r^l exp(-alpha r^2) = tolerance by a few Newton steps
        // on the logarithm, which is convex in r^2 for r beyond the maximum.
        let mut r = ((scale / tolerance).max(2.0).ln() / alpha).sqrt().max(1.0);
        for _ in 0..80 {
            let f = scale.ln() + angular_momentum as f64 * r.ln() - alpha * r * r - tolerance.ln();
            if f < 0.0 {
                break;
            }
            let df = angular_momentum as f64 / r - 2.0 * alpha * r;
            let step = if df.abs() < 1.0e-12 { 0.5 } else { f / df };
            let next = r - step;
            r = if next.is_finite() && next > r {
                next
            } else {
                r * 1.25
            };
        }
        cutoff = cutoff.max(r);
    }
    Ok(cutoff)
}

/// Settings for tabulating a Gaussian onto the logarithmic radial mesh.
#[derive(Clone, Copy, Debug)]
pub struct TabulationOptions {
    /// Innermost knot radius in bohr.
    pub first_radius: f64,
    /// Number of logarithmic knots.
    pub knot_count: usize,
    /// Orbital magnitude defining the confinement radius.
    pub cutoff_tolerance: f64,
}

impl Default for TabulationOptions {
    fn default() -> Self {
        Self {
            first_radius: 1.0e-5,
            knot_count: 1200,
            cutoff_tolerance: 1.0e-12,
        }
    }
}

/// Tabulates one contracted spherical Gaussian as a radial spline.
pub fn tabulate_contracted_gaussian(
    angular_momentum: usize,
    exponents: &[f64],
    coefficients: &[f64],
    options: &TabulationOptions,
) -> Result<RadialSpline> {
    if exponents.len() != coefficients.len() || exponents.is_empty() {
        bail!("contracted Gaussian needs matching, non-empty exponents and coefficients");
    }
    if options.knot_count < 16 {
        bail!("tabulation needs at least sixteen knots");
    }
    let r_cut = cutoff_for_tolerance(
        angular_momentum,
        exponents,
        coefficients,
        options.cutoff_tolerance,
    )?;

    let ratio = (r_cut / options.first_radius).ln() / (options.knot_count - 1) as f64;
    let radii: Vec<f64> = (0..options.knot_count)
        .map(|index| options.first_radius * (index as f64 * ratio).exp())
        .collect();
    let u: Vec<f64> = radii
        .iter()
        .map(|&r| contracted_u(angular_momentum, exponents, coefficients, r))
        .collect();
    let du: Vec<f64> = radii
        .iter()
        .map(|&r| contracted_du(angular_momentum, exponents, coefficients, r))
        .collect();

    RadialSpline::from_samples_and_derivatives(angular_momentum, radii, u, du, r_cut)
}

/// One contracted shell described the way a Gaussian basis file does.
#[derive(Clone, Debug)]
pub struct GaussianShellSpec {
    pub angular_momentum: usize,
    pub exponents: Vec<f64>,
    pub coefficients: Vec<f64>,
}

/// Builds a species basis whose shells are tabulated Gaussians.
pub fn species_from_gaussian_shells(
    element_z: u32,
    name: impl Into<String>,
    shells: &[GaussianShellSpec],
    options: &TabulationOptions,
) -> Result<Arc<SpeciesBasis>> {
    let mut tabulated = Vec::with_capacity(shells.len());
    for spec in shells {
        let radial = tabulate_contracted_gaussian(
            spec.angular_momentum,
            &spec.exponents,
            &spec.coefficients,
            options,
        )?;
        tabulated.push(NaoShell {
            radial: Arc::new(radial),
            label: format!("numerical-gaussian-l{}", spec.angular_momentum),
        });
    }
    Ok(Arc::new(SpeciesBasis::new(element_z, name, tabulated)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Analytic overlap of two normalized spherical Gaussian primitives on the
    /// same center: `<l alpha | l beta>` with unit-normalized harmonics.
    fn same_center_primitive_overlap(alpha: f64, beta: f64, angular_momentum: usize) -> f64 {
        let n_alpha = spherical_primitive_normalization(alpha, angular_momentum);
        let n_beta = spherical_primitive_normalization(beta, angular_momentum);
        let sum = alpha + beta;
        // integral_0^inf r^(2l+2) exp(-sum r^2) dr = Gamma(l+3/2) / (2 sum^(l+3/2))
        let double_factorial = odd_double_factorial(2 * angular_momentum + 1);
        let gamma = double_factorial / 2f64.powi(angular_momentum as i32 + 1) * PI.sqrt();
        n_alpha * n_beta * gamma / (2.0 * sum.powf(angular_momentum as f64 + 1.5))
    }

    #[test]
    fn primitive_normalization_makes_unit_self_overlap() {
        for angular_momentum in 0..=4 {
            for &alpha in &[0.13, 0.9, 3.7, 22.0] {
                let overlap = same_center_primitive_overlap(alpha, alpha, angular_momentum);
                assert!(
                    (overlap - 1.0).abs() < 1.0e-13,
                    "l={angular_momentum} alpha={alpha} overlap={overlap}"
                );
            }
        }
    }

    #[test]
    fn odd_double_factorial_matches_known_values() {
        assert_eq!(odd_double_factorial(1), 1.0);
        assert_eq!(odd_double_factorial(3), 3.0);
        assert_eq!(odd_double_factorial(5), 15.0);
        assert_eq!(odd_double_factorial(7), 105.0);
    }

    #[test]
    fn tabulated_radial_reproduces_the_analytic_function() {
        let exponents = vec![3.42525091, 0.62391373, 0.16885540];
        let coefficients = vec![0.15432897, 0.53532814, 0.44463454];
        let spline = tabulate_contracted_gaussian(
            0,
            &exponents,
            &coefficients,
            &TabulationOptions::default(),
        )
        .unwrap();

        for &r in &[0.01, 0.1, 0.5, 1.0, 2.0, 4.0] {
            let (u, _) = spline.eval_u(r);
            let exact = contracted_u(0, &exponents, &coefficients, r);
            // Cubic Hermite interpolation accuracy on this contraction is
            // ~1e-7 relative; this is the certified tabulation floor.
            assert!(
                (u - exact).abs() < 1.0e-6 * exact.abs().max(1.0),
                "u({r}) = {u} vs {exact}"
            );
        }
    }

    #[test]
    fn tabulated_p_shell_shape_is_regular_at_the_origin() {
        let spline =
            tabulate_contracted_gaussian(1, &[0.8], &[1.0], &TabulationOptions::default()).unwrap();
        let shape = spline.eval_shape(0.0);
        assert!(shape.f.is_finite());
        // f = u / r^2 -> N as r -> 0 for a single primitive.
        let expected = spherical_primitive_normalization(0.8, 1);
        assert!(
            (shape.f - expected).abs() < 1.0e-6,
            "{} vs {expected}",
            shape.f
        );
    }

    #[test]
    fn cutoff_puts_the_orbital_below_the_requested_tolerance() {
        for angular_momentum in 0..=3 {
            for &alpha in &[0.05, 0.4, 2.0] {
                let tolerance = 1.0e-12;
                let r_cut =
                    cutoff_for_tolerance(angular_momentum, &[alpha], &[1.0], tolerance).unwrap();
                let harmonic_bound = ((2 * angular_momentum + 1) as f64 / (4.0 * PI)).sqrt();
                let magnitude = spherical_primitive_normalization(alpha, angular_momentum)
                    * r_cut.powi(angular_momentum as i32)
                    * (-alpha * r_cut * r_cut).exp()
                    * harmonic_bound;
                assert!(
                    magnitude <= tolerance * 1.05,
                    "l={angular_momentum} alpha={alpha}: |phi({r_cut})| = {magnitude}"
                );
            }
        }
    }

    #[test]
    fn species_builder_reports_the_expected_orbital_count() {
        let shells = vec![
            GaussianShellSpec {
                angular_momentum: 0,
                exponents: vec![3.42525091, 0.62391373, 0.16885540],
                coefficients: vec![0.15432897, 0.53532814, 0.44463454],
            },
            GaussianShellSpec {
                angular_momentum: 1,
                exponents: vec![0.8],
                coefficients: vec![1.0],
            },
        ];
        let species = species_from_gaussian_shells(
            1,
            "numerical-sto-3g",
            &shells,
            &TabulationOptions::default(),
        )
        .unwrap();
        assert_eq!(species.orbital_count(), 4);
    }
}

/// Extracts one numerical species basis per atom from a Behemoth molecule.
///
/// This is the design document's bootstrap route: every contracted Gaussian
/// already loaded by Behemoth's own basis reader is tabulated as an NAO and
/// pushed through the identical spline, grid, and quadrature path. It needs no
/// external NAO data at all, and it guarantees that the analytic Gaussian
/// backend and this engine are evaluating the *same functions*, which is what
/// makes the oracle comparisons meaningful.
///
/// Shells are recovered from the flattened Cartesian AO list by grouping
/// consecutive functions that share an atom, an angular momentum, and a
/// primitive contraction.
///
/// # Angular momentum limit
///
/// Restricted to `s` and `p` shells. From `d` upward the Cartesian AO listing
/// used here has more components than the spherical representation this engine
/// uses, so recovering shells is still fine but the *ordering* of the
/// resulting spherical AOs would have to be verified against Behemoth's own
/// spherical basis builder before the oracle could be trusted. That check has
/// not been done, so higher shells are refused rather than silently mismatched.
pub fn species_bases_from_molecule(
    molecule: &mut crate::molecule::Molecule,
    options: &TabulationOptions,
) -> Result<Vec<Arc<SpeciesBasis>>> {
    molecule.flatten_atom_orbital_info_for_hamiltonian();

    let mut per_atom: Vec<Vec<GaussianShellSpec>> = vec![Vec::new(); molecule.natoms];
    let mut index = 0usize;
    let flat = &molecule.ao_data_flat;
    while index < flat.len() {
        let entry = &flat[index];
        let angular_momentum = (entry.lquant[0] + entry.lquant[1] + entry.lquant[2]).unsigned_abs();
        if angular_momentum > 1 {
            bail!(
                "the numerical-Gaussian importer supports s and p shells only, found l={angular_momentum}"
            );
        }
        let cartesian_components = (angular_momentum + 1) * (angular_momentum + 2) / 2;
        per_atom[entry.atomindex].push(GaussianShellSpec {
            angular_momentum,
            exponents: entry.exps.clone(),
            coefficients: entry.coeffs.clone(),
        });
        index += cartesian_components;
    }

    let mut species = Vec::with_capacity(molecule.natoms);
    for (atom_index, shells) in per_atom.into_iter().enumerate() {
        if shells.is_empty() {
            bail!("atom {} contributed no shells", atom_index + 1);
        }
        let atom = &molecule.atom[atom_index];
        species.push(species_from_gaussian_shells(
            u32::from(atom.nproton),
            format!("numerical-{}", atom.element),
            &shells,
            options,
        )?);
    }
    Ok(species)
}

/// Systematic enrichment of an auxiliary *generating* basis.
///
/// On-site products of the orbital basis alone span every one-centre AO
/// product exactly, but not the two-centre bond densities: measured on H2, the
/// RI residual stays near `2e-3` whether the orbital basis is STO-3G or
/// cc-pVDZ, while a single atom sits at the `1e-9` quadrature floor for both.
/// Growing the *orbital* basis therefore does not help; the auxiliary
/// generating set has to reach into the bond region itself.
///
/// This adds an even-tempered series per angular momentum, extended toward
/// diffuse exponents, which is what supplies that reach.
#[derive(Clone, Copy, Debug)]
pub struct AuxiliaryEnrichment {
    /// Even-tempered functions added per angular momentum.
    pub functions_per_angular_momentum: usize,
    /// Angular momenta added beyond the orbital maximum.
    pub extra_angular_momenta: usize,
    /// Factor by which the series extends below the smallest orbital exponent.
    pub diffuse_extension: f64,
}

impl Default for AuxiliaryEnrichment {
    fn default() -> Self {
        Self {
            functions_per_angular_momentum: 4,
            extra_angular_momenta: 1,
            diffuse_extension: 8.0,
        }
    }
}

/// Builds an enriched auxiliary generating basis from a molecule's shells.
///
/// The returned species are *not* the orbital basis: they are the input to
/// [`super::auxiliary::generate_species_auxiliary`], whose on-site products of
/// this richer set become the auxiliary functions. The orbital basis stays
/// untouched, so an analytic Gaussian oracle still compares identical orbitals.
pub fn auxiliary_generator_from_molecule(
    molecule: &mut crate::molecule::Molecule,
    options: &TabulationOptions,
    enrichment: &AuxiliaryEnrichment,
) -> Result<Vec<Arc<SpeciesBasis>>> {
    molecule.flatten_atom_orbital_info_for_hamiltonian();

    let mut per_atom: Vec<Vec<GaussianShellSpec>> = vec![Vec::new(); molecule.natoms];
    let mut index = 0usize;
    while index < molecule.ao_data_flat.len() {
        let entry = &molecule.ao_data_flat[index];
        let angular_momentum = (entry.lquant[0] + entry.lquant[1] + entry.lquant[2]).unsigned_abs();
        if angular_momentum > 1 {
            bail!(
                "the numerical-Gaussian importer supports s and p shells only, found l={angular_momentum}"
            );
        }
        per_atom[entry.atomindex].push(GaussianShellSpec {
            angular_momentum,
            exponents: entry.exps.clone(),
            coefficients: entry.coeffs.clone(),
        });
        index += (angular_momentum + 1) * (angular_momentum + 2) / 2;
    }

    let mut species = Vec::with_capacity(molecule.natoms);
    for (atom_index, mut shells) in per_atom.into_iter().enumerate() {
        if shells.is_empty() {
            bail!("atom {} contributed no shells", atom_index + 1);
        }
        let smallest = shells
            .iter()
            .flat_map(|shell| shell.exponents.iter())
            .cloned()
            .fold(f64::INFINITY, f64::min);
        let largest = shells
            .iter()
            .flat_map(|shell| shell.exponents.iter())
            .cloned()
            .fold(0.0_f64, f64::max);
        let orbital_max = shells
            .iter()
            .map(|shell| shell.angular_momentum)
            .max()
            .unwrap_or(0);

        let low = smallest / enrichment.diffuse_extension;
        let count = enrichment.functions_per_angular_momentum.max(1);
        // Geometric (even-tempered) series from the diffuse end up to the
        // largest orbital exponent.
        let ratio = if count > 1 {
            (largest / low).powf(1.0 / (count - 1) as f64)
        } else {
            1.0
        };
        let highest =
            (orbital_max + enrichment.extra_angular_momenta).min(MAX_ENRICHMENT_ANGULAR_MOMENTUM);
        for angular_momentum in 0..=highest {
            for step in 0..count {
                let exponent = low * ratio.powi(step as i32);
                shells.push(GaussianShellSpec {
                    angular_momentum,
                    exponents: vec![exponent],
                    coefficients: vec![1.0],
                });
            }
        }

        let atom = &molecule.atom[atom_index];
        species.push(species_from_gaussian_shells(
            u32::from(atom.nproton),
            format!("auxiliary-generator-{}", atom.element),
            &shells,
            options,
        )?);
    }
    Ok(species)
}

/// Highest angular momentum the enrichment will add.
///
/// Products reach `2L`, so this must stay within the tabulated harmonic range.
const MAX_ENRICHMENT_ANGULAR_MOMENTUM: usize = 3;
