//! Prepared Gaussian basis evaluation on molecular DFT grid batches.
//!
//! Numerical DFT repeatedly evaluates the same contracted basis at fixed grid
//! points while the density matrix changes. This module prepares normalization
//! and shell layout once, then fills a contiguous AO-by-point matrix for each
//! batch. It supports the exact Cartesian and real-spherical conventions used
//! by the existing integral and Hartree-Fock code.

use anyhow::{bail, Result};
use ndarray::Array2;
mod hessian_df;
mod hessian_p;
mod hessian_s;
mod screening;
mod xc_batches;
mod third;
pub(crate) use third::{hessian_slot, third_slot, AoSpatialDerivatives};

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::cartesian_to_spherical::{
    cartesian_to_spherical_transform, n_spherical, MAX_SPHERICAL_ANGULAR_MOMENTUM,
};
use crate::integrals::eri_mcmurchie::primitive_norm;
use crate::integrals::eri_obara_saika::n_cart;
use crate::molecule::Molecule;

use super::molecular_grid::MolecularGridBatch;

/// One contracted shell in the molecule's established shell order.
#[derive(Clone, Debug)]
struct PreparedAoShell {
    /// Conservative radius outside which values, gradients and Hessians are
    /// all bounded by 1e-18, including Cartesian/spherical normalization.
    derivative_support_squared: f64,
    center: [f64; 3],
    angular_momentum: usize,
    exponents: Vec<f64>,
    angular_components: Vec<[usize; 3]>,
    /// Row-major normalized coefficients: Cartesian component by primitive.
    normalized_coefficients: Vec<f64>,
    component_scales: Vec<f64>,
    hessian_df_tile: Option<usize>,
    first_ao: usize,
    output_count: usize,
    atom_index: usize,
}

/// Geometry and normalization data reused across all DFT grid evaluations.
#[derive(Clone, Debug)]
pub struct PreparedAoBasis {
    representation: RhfBasisRepresentation,
    shells: Vec<PreparedAoShell>,
    number_of_aos: usize,
}

impl PreparedAoBasis {
    /// Converts molecular basis shells into normalized grid-evaluation data.
    ///
    /// Primitive normalization is folded into the stored basis coefficients
    /// once during preparation. This is the same convention used by the
    /// molecular overlap, one-electron, and ERI APIs. No additional contraction
    /// normalization is applied because the basis-library coefficients already
    /// define the molecular contracted functions.
    pub fn new(molecule: &Molecule, representation: RhfBasisRepresentation) -> Result<Self> {
        let mut shells = Vec::new();
        let mut first_ao = 0usize;
        let hessian_df_tile = match std::env::var("BEHEMOTH_EXPERIMENT_HESSIAN_DF").as_deref() {
            Ok("general") => None,
            Ok("32") => Some(32),
            _ => Some(usize::MAX),
        };

        for (atom_index, atom) in molecule.atom.iter().enumerate() {
            for shell in &atom.basis.shells {
                let first_component = shell.lshells.first().ok_or_else(|| {
                    anyhow::anyhow!("a DFT basis shell has no Cartesian components")
                })?;
                let angular_momentum = first_component
                    .iter()
                    .map(|value| *value as usize)
                    .sum::<usize>();
                if shell.lshells.len() != n_cart(angular_momentum) {
                    bail!(
                        "DFT shell with angular momentum {angular_momentum} has {} Cartesian components, expected {}",
                        shell.lshells.len(),
                        n_cart(angular_momentum)
                    );
                }
                if representation == RhfBasisRepresentation::Spherical
                    && angular_momentum > MAX_SPHERICAL_ANGULAR_MOMENTUM
                {
                    bail!(
                        "real-spherical DFT grid evaluation supports angular momentum through {}, not {angular_momentum}",
                        MAX_SPHERICAL_ANGULAR_MOMENTUM
                    );
                }
                if shell.exponents.len() != shell.coefficients.len() || shell.exponents.is_empty() {
                    bail!("a DFT basis shell has inconsistent primitive data");
                }

                let angular_components = shell
                    .lshells
                    .iter()
                    .map(|component| {
                        if component.iter().any(|value| *value < 0) {
                            bail!("a DFT Cartesian angular exponent is negative");
                        }
                        Ok([
                            component[0] as usize,
                            component[1] as usize,
                            component[2] as usize,
                        ])
                    })
                    .collect::<Result<Vec<_>>>()?;

                let primitive_count = shell.exponents.len();
                let mut normalized_coefficients =
                    Vec::with_capacity(shell.lshells.len() * primitive_count);
                for angular in &shell.lshells {
                    normalized_coefficients.extend(
                        shell.exponents.iter().zip(&shell.coefficients).map(
                            |(&exponent, &coefficient)| {
                                coefficient * primitive_norm(exponent, angular)
                            },
                        ),
                    );
                }

                let output_count = match representation {
                    RhfBasisRepresentation::Cartesian => shell.lshells.len(),
                    RhfBasisRepresentation::Spherical => n_spherical(angular_momentum),
                };
                let mut prepared = PreparedAoShell {
                    derivative_support_squared: f64::INFINITY,
                    center: atom.coord,
                    angular_momentum,
                    exponents: shell.exponents.clone(),
                    angular_components,
                    normalized_coefficients,
                    component_scales: shell
                        .lshells
                        .iter()
                        .map(|angular| {
                            primitive_norm(1.0, angular) / primitive_norm(1.0, first_component)
                        })
                        .collect(),
                    hessian_df_tile,
                    first_ao,
                    output_count,
                    atom_index,
                };
                prepared.derivative_support_squared =
                    screening::derivative_support_squared(&prepared, representation);
                shells.push(prepared);
                first_ao += output_count;
            }
        }

        if first_ao == 0 {
            bail!("DFT AO evaluation requires a molecular basis");
        }
        Ok(Self {
            representation,
            shells,
            number_of_aos: first_ao,
        })
    }

    /// AO representation produced by evaluate_batch.
    pub const fn representation(&self) -> RhfBasisRepresentation {
        self.representation
    }

    /// Number of Cartesian or real-spherical AOs in an output batch.
    pub const fn number_of_aos(&self) -> usize {
        self.number_of_aos
    }

    /// Molecular atom index owning each AO, in the same row order as every
    /// evaluated batch.
    ///
    /// A nuclear gradient needs to know which atom's motion moves a given
    /// basis function; this mirrors the atom attribution already carried by
    /// `molecule.ao_data_flat[..].atomindex` for the analytic-integral AO
    /// order, but in whichever representation (Cartesian or real-spherical)
    /// this prepared basis itself uses.
    pub fn ao_atom_indices(&self) -> Vec<usize> {
        let mut indices = vec![0usize; self.number_of_aos];
        for shell in &self.shells {
            for offset in 0..shell.output_count {
                indices[shell.first_ao + offset] = shell.atom_index;
            }
        }
        indices
    }

    /// Evaluates all molecular AOs at every point in one grid batch.
    ///
    /// Rows follow the same molecular AO order as the integral matrices and
    /// columns follow the grid-batch order. Grid points are contiguous within
    /// each row, which is the layout used by later BLAS density contractions.
    pub fn evaluate_batch(&self, batch: MolecularGridBatch<'_>) -> Array2<f64> {
        let mut values = Array2::<f64>::zeros((self.number_of_aos, batch.len()));
        self.evaluate_batch_into(batch, &mut values);
        values
    }

    /// Fills a reusable AO matrix without reallocating it between SCF cycles.
    pub fn evaluate_batch_into(&self, batch: MolecularGridBatch<'_>, values: &mut Array2<f64>) {
        assert_eq!(values.dim(), (self.number_of_aos, batch.len()));
        values.fill(0.0);

        for shell in &self.shells {
            evaluate_shell(shell, self.representation, batch, values, shell.first_ao);
        }
    }

    /// Evaluates only a sorted, duplicate-free list of shells into a compact
    /// AO-by-point block.
    ///
    /// The returned AO indices map compact rows back to the molecular AO
    /// ordering. Only the selected active shells are evaluated, avoiding zero
    /// rows and exponentials for inactive shells.
    pub(crate) fn evaluate_active_shells_batch(
        &self,
        active_shells: &[usize],
        batch: MolecularGridBatch<'_>,
    ) -> (Vec<usize>, Array2<f64>) {
        assert!(active_shells.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(active_shells
            .last()
            .is_none_or(|&shell| shell < self.shells.len()));
        let active_aos = active_shells
            .iter()
            .map(|&shell| self.shells[shell].output_count)
            .sum::<usize>();
        let mut ao_indices = Vec::with_capacity(active_aos);
        let mut values = Array2::<f64>::zeros((active_aos, batch.len()));
        let mut output_offset = 0usize;
        for &shell_index in active_shells {
            let shell = &self.shells[shell_index];
            ao_indices.extend(shell.first_ao..shell.first_ao + shell.output_count);
            evaluate_shell(
                shell,
                self.representation,
                batch,
                &mut values,
                output_offset,
            );
            output_offset += shell.output_count;
        }
        (ao_indices, values)
    }

    /// Evaluates values and electron-coordinate derivatives only for a sorted,
    /// duplicate-free active-shell list. The compact row order and returned AO
    /// indices are identical to `evaluate_active_shells_batch`.
    pub(crate) fn evaluate_active_shells_batch_with_gradient(
        &self,
        active_shells: &[usize],
        batch: MolecularGridBatch<'_>,
    ) -> (Vec<usize>, AoValuesAndGradient) {
        assert!(active_shells.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(active_shells
            .last()
            .is_none_or(|&shell| shell < self.shells.len()));
        let active_aos = active_shells
            .iter()
            .map(|&shell| self.shells[shell].output_count)
            .sum::<usize>();
        let mut ao_indices = Vec::with_capacity(active_aos);
        let mut output = AoValuesAndGradient::zeros(active_aos, batch.len());
        let mut output_offset = 0usize;
        for &shell_index in active_shells {
            let shell = &self.shells[shell_index];
            ao_indices.extend(shell.first_ao..shell.first_ao + shell.output_count);
            evaluate_shell_with_gradient(
                shell,
                self.representation,
                batch,
                &mut output,
                output_offset,
            );
            output_offset += shell.output_count;
        }
        (ao_indices, output)
    }

    /// Evaluates AO values and their three Cartesian position derivatives.
    ///
    /// Generalized-gradient functionals need the density gradient, which is
    /// assembled from the derivatives of the basis functions with respect to
    /// the electron coordinate. The four output matrices share the layout of
    /// `evaluate_batch_into`, so every later contraction treats a derivative
    /// block exactly like the value block.
    pub fn evaluate_batch_with_gradient(
        &self,
        batch: MolecularGridBatch<'_>,
    ) -> AoValuesAndGradient {
        let mut output = AoValuesAndGradient::zeros(self.number_of_aos, batch.len());
        self.evaluate_batch_with_gradient_into(batch, &mut output);
        output
    }

    /// Fills reusable value and derivative matrices for one grid batch.
    pub fn evaluate_batch_with_gradient_into(
        &self,
        batch: MolecularGridBatch<'_>,
        output: &mut AoValuesAndGradient,
    ) {
        assert_eq!(output.values.dim(), (self.number_of_aos, batch.len()));
        output.values.fill(0.0);
        for derivative in &mut output.gradient {
            assert_eq!(derivative.dim(), (self.number_of_aos, batch.len()));
            derivative.fill(0.0);
        }

        for shell in &self.shells {
            evaluate_shell_with_gradient(shell, self.representation, batch, output, shell.first_ao);
        }
    }

    /// Evaluates AO values, their gradient, and their second position
    /// derivatives (the electron-coordinate Hessian).
    ///
    /// A generalized-gradient functional's nuclear gradient needs the
    /// derivative of the density-gradient invariant sigma with respect to
    /// nuclear position, which pulls one more derivative onto the basis
    /// functions than the energy or the plain gradient ever needs. This is
    /// the only place that extra derivative is required; every other DFT
    /// evaluation in this crate stops at `evaluate_batch_with_gradient`.
    pub fn evaluate_batch_with_hessian(
        &self,
        batch: MolecularGridBatch<'_>,
    ) -> AoValuesGradientAndHessian {
        let mut output = AoValuesGradientAndHessian::zeros(self.number_of_aos, batch.len());
        self.evaluate_batch_with_hessian_into(batch, &mut output);
        output
    }

    /// Evaluate only shells admitted by the same derivative-support bounds
    /// as the full Hessian evaluator, in compact rows with a global AO map.
    pub(crate) fn evaluate_compact_batch_with_hessian(
        &self,
        batch: MolecularGridBatch<'_>,
    ) -> (Vec<usize>, AoValuesGradientAndHessian) {
        let mut lower = [f64::INFINITY; 3];
        let mut upper = [f64::NEG_INFINITY; 3];
        for point in 0..batch.len() {
            for (axis, coordinates) in [batch.x, batch.y, batch.z].iter().enumerate() {
                lower[axis] = lower[axis].min(coordinates[point]);
                upper[axis] = upper[axis].max(coordinates[point]);
            }
        }
        let shells = self
            .shells
            .iter()
            .filter(|shell| {
                !(screening::batch_distance_squared(shell.center, lower, upper)
                    > shell.derivative_support_squared)
            })
            .collect::<Vec<_>>();
        let count = shells.iter().map(|shell| shell.output_count).sum();
        let mut output = AoValuesGradientAndHessian::zeros(count, batch.len());
        let mut indices = Vec::with_capacity(count);
        for shell in shells {
            let offset = indices.len();
            indices.extend(shell.first_ao..shell.first_ao + shell.output_count);
            evaluate_shell_with_hessian_at(shell, self.representation, batch, &mut output, offset);
        }
        (indices, output)
    }

    /// Fills reusable value, gradient, and Hessian matrices for one batch.
    pub fn evaluate_batch_with_hessian_into(
        &self,
        batch: MolecularGridBatch<'_>,
        output: &mut AoValuesGradientAndHessian,
    ) {
        assert_eq!(output.values.dim(), (self.number_of_aos, batch.len()));
        output.values.fill(0.0);
        for derivative in &mut output.gradient {
            assert_eq!(derivative.dim(), (self.number_of_aos, batch.len()));
            derivative.fill(0.0);
        }
        for second_derivative in &mut output.hessian {
            assert_eq!(second_derivative.dim(), (self.number_of_aos, batch.len()));
            second_derivative.fill(0.0);
        }

        let mut lower = [f64::INFINITY; 3];
        let mut upper = [f64::NEG_INFINITY; 3];
        for point in 0..batch.len() {
            for (k, axis) in [batch.x, batch.y, batch.z].iter().enumerate() {
                lower[k] = lower[k].min(axis[point]);
                upper[k] = upper[k].max(axis[point]);
            }
        }
        for shell in &self.shells {
            if screening::batch_distance_squared(shell.center, lower, upper)
                > shell.derivative_support_squared
            {
                continue;
            }
            evaluate_shell_with_hessian(shell, self.representation, batch, output);
        }
    }
}

/// AO values and their electron-coordinate derivatives on one grid batch.
///
/// `gradient[0]`, `gradient[1]`, and `gradient[2]` hold the x, y, and z
/// derivatives. Every matrix uses the AO-by-point layout of the value block.
#[derive(Clone, Debug)]
pub struct AoValuesAndGradient {
    pub values: Array2<f64>,
    pub gradient: [Array2<f64>; 3],
}

impl AoValuesAndGradient {
    /// Allocates value and derivative storage for one batch.
    pub fn zeros(number_of_aos: usize, points: usize) -> Self {
        Self {
            values: Array2::zeros((number_of_aos, points)),
            gradient: [
                Array2::zeros((number_of_aos, points)),
                Array2::zeros((number_of_aos, points)),
                Array2::zeros((number_of_aos, points)),
            ],
        }
    }

    /// Number of grid points represented by this batch.
    pub fn points(&self) -> usize {
        self.values.ncols()
    }
}

/// AO values, gradient, and second position derivatives on one grid batch.
///
/// `hessian` holds the six independent second derivatives in the fixed order
/// xx, xy, xz, yy, yz, zz (the upper triangle of the symmetric electron-
/// coordinate Hessian). Every matrix uses the AO-by-point layout of the value
/// block, exactly like `AoValuesAndGradient`.
#[derive(Clone, Debug)]
pub struct AoValuesGradientAndHessian {
    pub values: Array2<f64>,
    pub gradient: [Array2<f64>; 3],
    pub hessian: [Array2<f64>; 6],
}

/// Index into `AoValuesGradientAndHessian::hessian` for one pair of axes.
#[inline]
const fn hessian_index(first_axis: usize, second_axis: usize) -> usize {
    let (a, b) = if first_axis <= second_axis {
        (first_axis, second_axis)
    } else {
        (second_axis, first_axis)
    };
    // Upper-triangle offsets for a 3x3 symmetric matrix: xx=0, xy=1, xz=2,
    // yy=3, yz=4, zz=5.
    match (a, b) {
        (0, 0) => 0,
        (0, 1) => 1,
        (0, 2) => 2,
        (1, 1) => 3,
        (1, 2) => 4,
        (2, 2) => 5,
        _ => panic!("axis indices must each be in 0..3"),
    }
}

impl AoValuesGradientAndHessian {
    /// Allocates value, gradient, and Hessian storage for one batch.
    pub fn zeros(number_of_aos: usize, points: usize) -> Self {
        Self {
            values: Array2::zeros((number_of_aos, points)),
            gradient: [
                Array2::zeros((number_of_aos, points)),
                Array2::zeros((number_of_aos, points)),
                Array2::zeros((number_of_aos, points)),
            ],
            hessian: [
                Array2::zeros((number_of_aos, points)),
                Array2::zeros((number_of_aos, points)),
                Array2::zeros((number_of_aos, points)),
                Array2::zeros((number_of_aos, points)),
                Array2::zeros((number_of_aos, points)),
                Array2::zeros((number_of_aos, points)),
            ],
        }
    }

    /// Number of grid points represented by this batch.
    pub fn points(&self) -> usize {
        self.values.ncols()
    }

    /// Reads the second derivative for one (possibly unordered) axis pair.
    #[inline]
    pub fn hessian_component(&self, first_axis: usize, second_axis: usize) -> &Array2<f64> {
        &self.hessian[hessian_index(first_axis, second_axis)]
    }
}

/// Evaluates one shell together with its position derivatives and its
/// electron-coordinate Hessian.
///
/// Differentiating a Cartesian Gaussian component `x^i y^j z^k exp(-a r^2)`
/// twice introduces one more contribution than the first derivative already
/// computed in `evaluate_shell_with_gradient`: a term weighted by `a^2`, from
/// differentiating the exponential twice. Three primitive-contracted radial
/// sums (weighted by `a^0`, `a^1`, `a^2`) are therefore accumulated once per
/// Cartesian component per point, and every one of the value, gradient, and
/// six Hessian components is assembled from those same three sums combined
/// with axis-specific angular powers -- exactly the structure
/// `evaluate_shell_with_gradient` already uses for the value and gradient,
/// extended by the one additional order Hessians require. The diagonal
/// second derivative in direction `a` (angular power `n = angular[a]`) is
/// ```text
/// d^2/da^2 [x^i y^j z^k R(r)] =
///     [ n(n-1) a^(n-2) R0  -  2(2n+1) a^n R1  +  4 a^(n+2) R2 ] * (other two axes' powers)
/// ```
/// and the mixed second derivative in two distinct directions `a`, `b` (with
/// angular powers `na`, `nb`) is
/// ```text
/// d^2/da db [...] =
///     [ na*nb a^(na-1) b^(nb-1) R0
///       - 2 na a^(na-1) b^(nb+1) R1
///       - 2 nb a^(na+1) b^(nb-1) R1
///       + 4 a^(na+1) b^(nb+1) R2 ] * (third axis's power)
/// ```
/// where R0, R1, R2 are the radial sums weighted by the primitive exponent to
/// the zeroth, first, and second power. A power raised below zero (an
/// angular index of zero differentiated twice, or a mixed derivative in a
/// direction the component does not depend on) contributes zero, the same
/// guard already used for the first derivative.
fn evaluate_shell_with_hessian(
    shell: &PreparedAoShell,
    representation: RhfBasisRepresentation,
    batch: MolecularGridBatch<'_>,
    output: &mut AoValuesGradientAndHessian,
) {
    evaluate_shell_with_hessian_at(shell, representation, batch, output, shell.first_ao);
}

fn evaluate_shell_with_hessian_at(
    shell: &PreparedAoShell,
    representation: RhfBasisRepresentation,
    batch: MolecularGridBatch<'_>,
    output: &mut AoValuesGradientAndHessian,
    output_offset: usize,
) {
    let contiguous = output.values.is_standard_layout()
        && output.gradient.iter().all(|a| a.is_standard_layout())
        && output.hessian.iter().all(|a| a.is_standard_layout());
    if shell.angular_momentum == 0 && contiguous {
        hessian_s::evaluate(shell, batch, output, output_offset);
        return;
    }
    if shell.angular_momentum == 1
        && contiguous
        && shell
            .normalized_coefficients
            .chunks(shell.exponents.len())
            .all(|c| c == &shell.normalized_coefficients[..shell.exponents.len()])
    {
        hessian_p::evaluate(shell, batch, output, output_offset);
        return;
    }
    if contiguous && matches!(shell.angular_momentum, 2 | 3) {
        if let Some(tile) = shell.hessian_df_tile {
            hessian_df::evaluate(shell, representation, batch, output, output_offset, tile);
            return;
        }
    }
    evaluate_shell_with_hessian_general_at(shell, representation, batch, output, output_offset);
}

fn evaluate_shell_with_hessian_general(
    shell: &PreparedAoShell,
    representation: RhfBasisRepresentation,
    batch: MolecularGridBatch<'_>,
    output: &mut AoValuesGradientAndHessian,
) {
    evaluate_shell_with_hessian_general_at(shell, representation, batch, output, shell.first_ao);
}

fn evaluate_shell_with_hessian_general_at(
    shell: &PreparedAoShell,
    representation: RhfBasisRepresentation,
    batch: MolecularGridBatch<'_>,
    output: &mut AoValuesGradientAndHessian,
    output_offset: usize,
) {
    let primitive_count = shell.exponents.len();
    let cartesian_count = shell.angular_components.len();
    let spherical_transform = (representation == RhfBasisRepresentation::Spherical)
        .then(|| cartesian_to_spherical_transform(shell.angular_momentum));
    let mut exponentials = vec![0.0; primitive_count];
    // Two extra powers are needed because the diagonal second derivative
    // raises one index by two.
    let mut x_powers = vec![1.0; shell.angular_momentum + 3];
    let mut y_powers = vec![1.0; shell.angular_momentum + 3];
    let mut z_powers = vec![1.0; shell.angular_momentum + 3];
    let mut cartesian_values = vec![0.0; cartesian_count];
    let mut cartesian_gradient = vec![[0.0; 3]; cartesian_count];
    let mut cartesian_hessian = vec![[0.0; 6]; cartesian_count];

    // A power at a negative index is defined as zero (see the doc comment);
    // `power_at` centers the lookup so `offset` may be -2..=2.
    #[inline]
    fn power_at(powers: &[f64], power: usize, offset: isize) -> f64 {
        let shifted = power as isize + offset;
        if shifted < 0 {
            0.0
        } else {
            powers[shifted as usize]
        }
    }

    for point in 0..batch.len() {
        let displacement = [
            batch.x[point] - shell.center[0],
            batch.y[point] - shell.center[1],
            batch.z[point] - shell.center[2],
        ];
        let radius_squared = displacement[0] * displacement[0]
            + displacement[1] * displacement[1]
            + displacement[2] * displacement[2];

        // Outputs have already been zeroed. The same conservative bound used
        // for a whole batch also avoids work for exterior points within a
        // batch that intersects the shell's support.
        if radius_squared > shell.derivative_support_squared {
            continue;
        }

        for power in 1..x_powers.len() {
            x_powers[power] = x_powers[power - 1] * displacement[0];
            y_powers[power] = y_powers[power - 1] * displacement[1];
            z_powers[power] = z_powers[power - 1] * displacement[2];
        }
        for primitive in 0..primitive_count {
            exponentials[primitive] = (-shell.exponents[primitive] * radius_squared).exp();
        }

        for (component, angular) in shell.angular_components.iter().enumerate() {
            let coefficient_start = component * primitive_count;
            let mut radial0 = 0.0;
            let mut radial1 = 0.0;
            let mut radial2 = 0.0;
            for primitive in 0..primitive_count {
                let contribution = shell.normalized_coefficients[coefficient_start + primitive]
                    * exponentials[primitive];
                let alpha = shell.exponents[primitive];
                radial0 += contribution;
                radial1 += alpha * contribution;
                radial2 += alpha * alpha * contribution;
            }

            let powers_by_axis = [&x_powers, &y_powers, &z_powers];
            let power =
                |axis: usize, offset: isize| power_at(powers_by_axis[axis], angular[axis], offset);

            let base_power = [power(0, 0), power(1, 0), power(2, 0)];
            cartesian_values[component] = base_power[0] * base_power[1] * base_power[2] * radial0;

            for axis in 0..3 {
                let complementary = base_power[(axis + 1) % 3] * base_power[(axis + 2) % 3];
                let n = angular[axis] as f64;
                cartesian_gradient[component][axis] = complementary
                    * (n * power(axis, -1) * radial0 - 2.0 * power(axis, 1) * radial1);
            }

            // The Hessian has six fixed entries. Hoist angular lookups and
            // expose constant axes rather than rediscovering them in nested
            // loops for every component at every quadrature point.
            let n = angular.map(|v| v as f64);
            let lower = [power(0, -1), power(1, -1), power(2, -1)];
            let lower2 = [power(0, -2), power(1, -2), power(2, -2)];
            let upper = [power(0, 1), power(1, 1), power(2, 1)];
            let upper2 = [power(0, 2), power(1, 2), power(2, 2)];
            let diagonal = |a: usize, b: usize, c: usize| {
                base_power[b]
                    * base_power[c]
                    * (n[a] * (n[a] - 1.0) * lower2[a] * radial0
                        - 2.0 * (2.0 * n[a] + 1.0) * base_power[a] * radial1
                        + 4.0 * upper2[a] * radial2)
            };
            let mixed = |a: usize, b: usize, c: usize| {
                base_power[c]
                    * (n[a] * n[b] * lower[a] * lower[b] * radial0
                        - 2.0 * n[a] * lower[a] * upper[b] * radial1
                        - 2.0 * n[b] * upper[a] * lower[b] * radial1
                        + 4.0 * upper[a] * upper[b] * radial2)
            };
            cartesian_hessian[component] = [
                diagonal(0, 1, 2),
                mixed(0, 1, 2),
                mixed(0, 2, 1),
                diagonal(1, 0, 2),
                mixed(1, 2, 0),
                diagonal(2, 0, 1),
            ];
        }

        match representation {
            RhfBasisRepresentation::Cartesian => {
                for component in 0..cartesian_count {
                    let ao = output_offset + component;
                    output.values[(ao, point)] = cartesian_values[component];
                    for axis in 0..3 {
                        output.gradient[axis][(ao, point)] = cartesian_gradient[component][axis];
                    }
                    for entry in 0..6 {
                        output.hessian[entry][(ao, point)] = cartesian_hessian[component][entry];
                    }
                }
            }
            RhfBasisRepresentation::Spherical => {
                let transform = spherical_transform.as_ref().unwrap();
                debug_assert_eq!(transform.spherical_count(), shell.output_count);
                for spherical in 0..transform.spherical_count() {
                    let ao = output_offset + spherical;
                    let mut value = 0.0;
                    let mut gradient = [0.0; 3];
                    let mut hessian = [0.0; 6];
                    for cartesian in 0..cartesian_count {
                        let coefficient = transform.coefficient(spherical, cartesian);
                        if coefficient == 0.0 {
                            continue;
                        }
                        value += coefficient * cartesian_values[cartesian];
                        for axis in 0..3 {
                            gradient[axis] += coefficient * cartesian_gradient[cartesian][axis];
                        }
                        for entry in 0..6 {
                            hessian[entry] += coefficient * cartesian_hessian[cartesian][entry];
                        }
                    }
                    output.values[(ao, point)] = value;
                    for axis in 0..3 {
                        output.gradient[axis][(ao, point)] = gradient[axis];
                    }
                    for entry in 0..6 {
                        output.hessian[entry][(ao, point)] = hessian[entry];
                    }
                }
            }
        }
    }
}

/// Evaluates one shell together with its position derivatives.
///
/// A Cartesian Gaussian component is x^i y^j z^k times a contracted radial
/// factor. Differentiating with respect to the electron coordinate lowers one
/// angular power and adds a term from the exponential:
/// ```text
/// d/dx [ x^i R(r) ] = i x^(i-1) R(r) - 2 alpha x^(i+1) exp(-alpha r^2)
/// ```
/// The two contributions need different radial contractions, so the primitive
/// loop accumulates the ordinary radial sum and the exponent-weighted radial
/// sum at the same time. Every primitive exponential is therefore evaluated
/// once per point for the whole shell, exactly as in the value-only path.
fn evaluate_shell_with_gradient(
    shell: &PreparedAoShell,
    representation: RhfBasisRepresentation,
    batch: MolecularGridBatch<'_>,
    output: &mut AoValuesAndGradient,
    output_offset: usize,
) {
    let primitive_count = shell.exponents.len();
    let cartesian_count = shell.angular_components.len();
    let mut exponentials = vec![0.0; primitive_count];
    // One extra power is needed because a derivative raises one index.
    let mut x_powers = vec![1.0; shell.angular_momentum + 2];
    let mut y_powers = vec![1.0; shell.angular_momentum + 2];
    let mut z_powers = vec![1.0; shell.angular_momentum + 2];
    let mut cartesian_values = vec![0.0; cartesian_count];
    let mut cartesian_gradient = vec![[0.0; 3]; cartesian_count];

    for point in 0..batch.len() {
        let displacement = [
            batch.x[point] - shell.center[0],
            batch.y[point] - shell.center[1],
            batch.z[point] - shell.center[2],
        ];
        let radius_squared = displacement[0] * displacement[0]
            + displacement[1] * displacement[1]
            + displacement[2] * displacement[2];

        for power in 1..x_powers.len() {
            x_powers[power] = x_powers[power - 1] * displacement[0];
            y_powers[power] = y_powers[power - 1] * displacement[1];
            z_powers[power] = z_powers[power - 1] * displacement[2];
        }
        for primitive in 0..primitive_count {
            exponentials[primitive] = (-shell.exponents[primitive] * radius_squared).exp();
        }

        for (component, angular) in shell.angular_components.iter().enumerate() {
            let coefficient_start = component * primitive_count;
            let mut radial = 0.0;
            let mut exponent_weighted_radial = 0.0;
            for primitive in 0..primitive_count {
                let contribution = shell.normalized_coefficients[coefficient_start + primitive]
                    * exponentials[primitive];
                radial += contribution;
                exponent_weighted_radial += shell.exponents[primitive] * contribution;
            }

            // Angular factors at the shell powers, and at each power raised by
            // one as produced by differentiating the Gaussian exponential.
            let powers = [
                x_powers[angular[0]],
                y_powers[angular[1]],
                z_powers[angular[2]],
            ];
            let raised_powers = [
                x_powers[angular[0] + 1],
                y_powers[angular[1] + 1],
                z_powers[angular[2] + 1],
            ];
            cartesian_values[component] = powers[0] * powers[1] * powers[2] * radial;

            // Each direction shares the other two angular factors. The
            // complementary product is formed by multiplication rather than by
            // dividing the full product, because an angular factor is exactly
            // zero whenever the point lies on a coordinate plane of the shell
            // centre.
            for axis in 0..3 {
                let complementary = powers[(axis + 1) % 3] * powers[(axis + 2) % 3];
                let lowered = if angular[axis] == 0 {
                    0.0
                } else {
                    let lowered_power = match axis {
                        0 => x_powers[angular[0] - 1],
                        1 => y_powers[angular[1] - 1],
                        _ => z_powers[angular[2] - 1],
                    };
                    angular[axis] as f64 * lowered_power
                };
                cartesian_gradient[component][axis] = complementary
                    * (lowered * radial - 2.0 * raised_powers[axis] * exponent_weighted_radial);
            }
        }

        match representation {
            RhfBasisRepresentation::Cartesian => {
                for component in 0..cartesian_count {
                    let ao = output_offset + component;
                    output.values[(ao, point)] = cartesian_values[component];
                    for axis in 0..3 {
                        output.gradient[axis][(ao, point)] = cartesian_gradient[component][axis];
                    }
                }
            }
            RhfBasisRepresentation::Spherical => {
                // The Cartesian-to-spherical coefficients are constants, so the
                // identical transformation applies to the value and to every
                // derivative component.
                let transform = cartesian_to_spherical_transform(shell.angular_momentum);
                debug_assert_eq!(transform.spherical_count(), shell.output_count);
                for spherical in 0..transform.spherical_count() {
                    let ao = output_offset + spherical;
                    let mut value = 0.0;
                    let mut gradient = [0.0; 3];
                    for cartesian in 0..cartesian_count {
                        let coefficient = transform.coefficient(spherical, cartesian);
                        if coefficient == 0.0 {
                            continue;
                        }
                        value += coefficient * cartesian_values[cartesian];
                        for axis in 0..3 {
                            gradient[axis] += coefficient * cartesian_gradient[cartesian][axis];
                        }
                    }
                    output.values[(ao, point)] = value;
                    for axis in 0..3 {
                        output.gradient[axis][(ao, point)] = gradient[axis];
                    }
                }
            }
        }
    }
}

/// Evaluates one shell while sharing exponentials across all its components.
fn evaluate_shell(
    shell: &PreparedAoShell,
    representation: RhfBasisRepresentation,
    batch: MolecularGridBatch<'_>,
    output: &mut Array2<f64>,
    output_offset: usize,
) {
    let primitive_count = shell.exponents.len();
    let cartesian_count = shell.angular_components.len();
    let mut exponentials = vec![0.0; primitive_count];
    let mut x_powers = vec![1.0; shell.angular_momentum + 1];
    let mut y_powers = vec![1.0; shell.angular_momentum + 1];
    let mut z_powers = vec![1.0; shell.angular_momentum + 1];
    let mut cartesian_values = vec![0.0; cartesian_count];

    for point in 0..batch.len() {
        let dx = batch.x[point] - shell.center[0];
        let dy = batch.y[point] - shell.center[1];
        let dz = batch.z[point] - shell.center[2];
        let radius_squared = dx * dx + dy * dy + dz * dz;

        for power in 1..=shell.angular_momentum {
            x_powers[power] = x_powers[power - 1] * dx;
            y_powers[power] = y_powers[power - 1] * dy;
            z_powers[power] = z_powers[power - 1] * dz;
        }
        for primitive in 0..primitive_count {
            exponentials[primitive] = (-shell.exponents[primitive] * radius_squared).exp();
        }

        for (component, angular) in shell.angular_components.iter().enumerate() {
            let coefficient_start = component * primitive_count;
            let radial = (0..primitive_count)
                .map(|primitive| {
                    shell.normalized_coefficients[coefficient_start + primitive]
                        * exponentials[primitive]
                })
                .sum::<f64>();
            cartesian_values[component] =
                x_powers[angular[0]] * y_powers[angular[1]] * z_powers[angular[2]] * radial;
        }

        match representation {
            RhfBasisRepresentation::Cartesian => {
                for (component, &value) in cartesian_values.iter().enumerate() {
                    output[(output_offset + component, point)] = value;
                }
            }
            RhfBasisRepresentation::Spherical => {
                let transform = cartesian_to_spherical_transform(shell.angular_momentum);
                debug_assert_eq!(transform.spherical_count(), shell.output_count);
                for spherical in 0..transform.spherical_count() {
                    let value = cartesian_values
                        .iter()
                        .enumerate()
                        .map(|(cartesian, &cartesian_value)| {
                            transform.coefficient(spherical, cartesian) * cartesian_value
                        })
                        .sum::<f64>();
                    output[(output_offset + spherical, point)] = value;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::molecule::Molecule;

    use super::super::molecular_grid::MolecularGridBatch;

    /// Builds an off-grid point batch, including points that lie on a
    /// coordinate plane of some shell centre. Those points are the edge case
    /// in the analytic gradient's complementary-product construction, because
    /// an angular factor there is exactly zero.
    fn sample_points() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<usize>) {
        let x = vec![0.4, -0.7, 1.3, 0.0, 0.9, 0.0, -0.3];
        let y = vec![0.6, 0.2, -0.5, 0.8, 0.0, 0.0, 1.1];
        let z = vec![-0.3, 0.9, 0.1, -0.6, -0.2, 0.7, 0.0];
        let weights = vec![1.0; x.len()];
        let owners = vec![0; x.len()];
        (x, y, z, weights, owners)
    }

    fn finite_difference_gradient_matches(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
    ) {
        let basis = PreparedAoBasis::new(molecule, representation).unwrap();
        let (x, y, z, weights, owners) = sample_points();
        let step = 1.0e-5;

        let analytic = basis.evaluate_batch_with_gradient(MolecularGridBatch {
            x: &x,
            y: &y,
            z: &z,
            weights: &weights,
            owners: &owners,
        });

        for axis in 0..3 {
            let mut plus = [x.clone(), y.clone(), z.clone()];
            let mut minus = [x.clone(), y.clone(), z.clone()];
            for point in 0..x.len() {
                plus[axis][point] += step;
                minus[axis][point] -= step;
            }
            let forward = basis.evaluate_batch(MolecularGridBatch {
                x: &plus[0],
                y: &plus[1],
                z: &plus[2],
                weights: &weights,
                owners: &owners,
            });
            let backward = basis.evaluate_batch(MolecularGridBatch {
                x: &minus[0],
                y: &minus[1],
                z: &minus[2],
                weights: &weights,
                owners: &owners,
            });

            for ao in 0..basis.number_of_aos() {
                for point in 0..x.len() {
                    let numerical = (forward[(ao, point)] - backward[(ao, point)]) / (2.0 * step);
                    let difference = (analytic.gradient[axis][(ao, point)] - numerical).abs();
                    assert!(
                        difference < 1.0e-6,
                        "axis {axis}, AO {ao}, point {point}: analytic {} vs numerical {numerical} ({representation:?})",
                        analytic.gradient[axis][(ao, point)],
                    );
                }
            }
        }
    }

    #[test]
    fn cartesian_ao_gradient_matches_finite_difference_through_d_shells() {
        // def2-svp on carbon and oxygen exercises s, p, and d shells together,
        // and the second atom's off-origin centre exercises the shifted-shell
        // path alongside the origin-centred shell.
        let molecule = Molecule::new(
            "2
CO
C 0.0 0.0 0.0
O 0.0 0.0 1.128
",
        )
        .basis("def2-svp");
        finite_difference_gradient_matches(&molecule, RhfBasisRepresentation::Cartesian);
    }

    #[test]
    fn spherical_ao_gradient_matches_finite_difference_through_d_shells() {
        let molecule = Molecule::new(
            "2
CO
C 0.0 0.0 0.0
O 0.0 0.0 1.128
",
        )
        .basis("def2-svp");
        finite_difference_gradient_matches(&molecule, RhfBasisRepresentation::Spherical);
    }

    #[test]
    fn ao_gradient_matches_finite_difference_for_water_sto3g() {
        let water = Molecule::new(
            "3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
",
        )
        .basis("sto-3g");
        finite_difference_gradient_matches(&water, RhfBasisRepresentation::Cartesian);
        finite_difference_gradient_matches(&water, RhfBasisRepresentation::Spherical);
    }

    /// Checks the analytic Hessian against a central finite difference of the
    /// already-validated analytic *gradient* (not of the raw AO value), so a
    /// failure here isolates a genuine second-derivative bug rather than
    /// reproducing whatever the first-derivative test already covers.
    fn finite_difference_hessian_matches(
        molecule: &Molecule,
        representation: RhfBasisRepresentation,
    ) {
        let basis = PreparedAoBasis::new(molecule, representation).unwrap();
        let (x, y, z, weights, owners) = sample_points();
        let step = 1.0e-5;

        let analytic = basis.evaluate_batch_with_hessian(MolecularGridBatch {
            x: &x,
            y: &y,
            z: &z,
            weights: &weights,
            owners: &owners,
        });

        for axis in 0..3 {
            let mut plus = [x.clone(), y.clone(), z.clone()];
            let mut minus = [x.clone(), y.clone(), z.clone()];
            for point in 0..x.len() {
                plus[axis][point] += step;
                minus[axis][point] -= step;
            }
            let forward = basis.evaluate_batch_with_gradient(MolecularGridBatch {
                x: &plus[0],
                y: &plus[1],
                z: &plus[2],
                weights: &weights,
                owners: &owners,
            });
            let backward = basis.evaluate_batch_with_gradient(MolecularGridBatch {
                x: &minus[0],
                y: &minus[1],
                z: &minus[2],
                weights: &weights,
                owners: &owners,
            });

            for second_axis in 0..3 {
                for ao in 0..basis.number_of_aos() {
                    for point in 0..x.len() {
                        let numerical = (forward.gradient[second_axis][(ao, point)]
                            - backward.gradient[second_axis][(ao, point)])
                            / (2.0 * step);
                        let analytic_value =
                            analytic.hessian_component(axis, second_axis)[(ao, point)];
                        let difference = (analytic_value - numerical).abs();
                        assert!(
                            difference < 1.0e-5,
                            "d/d{axis} of gradient[{second_axis}], AO {ao}, point {point}: \
                             analytic {analytic_value} vs numerical {numerical} ({representation:?})",
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn specialized_hessians_match_general_kernel_and_support_fortran_outputs() {
        use ndarray::ShapeBuilder;
        let molecule = Molecule::new(
            "2
HCl
Cl .1 -.2 .3
H .3 .1 1.4
",
        )
        .basis("def2-tzvp");
        let (mut x, mut y, mut z, mut weights, mut owners) = sample_points();
        // Multiple complete 32-point tiles and a partial tail, with distinct
        // points so a tile-offset/layout error cannot accidentally pass.
        for p in 0..65 {
            x.push((p as f64 * 0.37).sin() * 2.0);
            y.push((p as f64 * 0.51).cos() * 1.7);
            z.push((p as f64 * 0.19).sin() * 2.3);
            weights.push(1.0);
            owners.push(0);
        }
        x.push(1e100);
        y.push(-1e100);
        z.push(1e100);
        weights.push(1.0);
        owners.push(0);
        let batch = MolecularGridBatch {
            x: &x,
            y: &y,
            z: &z,
            weights: &weights,
            owners: &owners,
        };
        for rep in [
            RhfBasisRepresentation::Cartesian,
            RhfBasisRepresentation::Spherical,
        ] {
            let mut basis = PreparedAoBasis::new(&molecule, rep).unwrap();
            let mut expected = AoValuesGradientAndHessian::zeros(basis.number_of_aos(), x.len());
            for shell in &basis.shells {
                evaluate_shell_with_hessian_general(shell, rep, batch, &mut expected);
            }
            for tile in [None, Some(usize::MAX), Some(32)] {
                for shell in &mut basis.shells {
                    shell.hessian_df_tile = tile;
                }
                let mut strided = AoValuesGradientAndHessian {
                    values: Array2::zeros((basis.number_of_aos(), x.len()).f()),
                    gradient: std::array::from_fn(|_| {
                        Array2::zeros((basis.number_of_aos(), x.len()).f())
                    }),
                    hessian: std::array::from_fn(|_| {
                        Array2::zeros((basis.number_of_aos(), x.len()).f())
                    }),
                };
                basis.evaluate_batch_with_hessian_into(batch, &mut strided);
                for actual in [basis.evaluate_batch_with_hessian(batch), strided] {
                    for (a, b) in std::iter::once((&actual.values, &expected.values))
                        .chain(actual.gradient.iter().zip(&expected.gradient))
                        .chain(actual.hessian.iter().zip(&expected.hessian))
                    {
                        assert!(a
                            .iter()
                            .zip(b)
                            .all(|(x, y)| (x - y).abs() < 2e-13 * (1.0 + y.abs())));
                    }
                }
            }
        }
    }

    #[test]
    fn rijk_mgga_compact_hessians_match_full_mapping() {
        let molecule = Molecule::new(
            "2
HCl
Cl .1 -.2 .3
H .3 .1 1.4
",
        )
        .basis("def2-tzvp");
        for rep in [
            RhfBasisRepresentation::Cartesian,
            RhfBasisRepresentation::Spherical,
        ] {
            let basis = PreparedAoBasis::new(&molecule, rep).unwrap();
            let mut saw_partial = false;
            for shift in [0.0, 4.0, 1000.0] {
                let (mut x, y, z, weights, owners) = sample_points();
                for value in &mut x {
                    *value += shift;
                }
                let batch = MolecularGridBatch {
                    x: &x,
                    y: &y,
                    z: &z,
                    weights: &weights,
                    owners: &owners,
                };
                let full = basis.evaluate_batch_with_hessian(batch);
                let (indices, compact) = basis.evaluate_compact_batch_with_hessian(batch);
                assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
                saw_partial |= !indices.is_empty() && indices.len() < basis.number_of_aos();
                for (actual, expected) in std::iter::once((&compact.values, &full.values))
                    .chain(compact.gradient.iter().zip(&full.gradient))
                    .chain(compact.hessian.iter().zip(&full.hessian))
                {
                    assert_eq!(actual.nrows(), indices.len());
                    for global in 0..basis.number_of_aos() {
                        let local = indices.binary_search(&global).ok();
                        for point in 0..x.len() {
                            let value = local.map_or(0.0, |row| actual[(row, point)]);
                            assert_eq!(
                                value,
                                expected[(global, point)],
                                "compact Hessian mismatch AO={global} point={point} rep={rep:?}"
                            );
                        }
                    }
                }
            }
            assert!(
                saw_partial,
                "test must exercise compact nonempty shell subsets"
            );
        }
    }

    #[test]
    fn cartesian_ao_hessian_matches_finite_difference_through_d_shells() {
        let molecule = Molecule::new(
            "2
CO
C 0.0 0.0 0.0
O 0.0 0.0 1.128
",
        )
        .basis("def2-svp");
        finite_difference_hessian_matches(&molecule, RhfBasisRepresentation::Cartesian);
    }

    #[test]
    fn spherical_ao_hessian_matches_finite_difference_through_d_shells() {
        let molecule = Molecule::new(
            "2
CO
C 0.0 0.0 0.0
O 0.0 0.0 1.128
",
        )
        .basis("def2-svp");
        finite_difference_hessian_matches(&molecule, RhfBasisRepresentation::Spherical);
    }

    #[test]
    fn ao_hessian_matches_finite_difference_through_f_shells() {
        let molecule = Molecule::new(
            "2
HCl
Cl .1 -.2 .3
H .3 .1 1.4
",
        )
        .basis("def2-tzvp");
        finite_difference_hessian_matches(&molecule, RhfBasisRepresentation::Cartesian);
        finite_difference_hessian_matches(&molecule, RhfBasisRepresentation::Spherical);
    }

    #[test]
    fn ao_hessian_matches_finite_difference_for_water_sto3g() {
        let water = Molecule::new(
            "3
water
O 0.0 0.0 0.0
H 0.0 0.757 0.586
H 0.0 -0.757 0.586
",
        )
        .basis("sto-3g");
        finite_difference_hessian_matches(&water, RhfBasisRepresentation::Cartesian);
        finite_difference_hessian_matches(&water, RhfBasisRepresentation::Spherical);
    }

    #[test]
    fn ao_hessian_is_symmetric_and_values_gradient_agree_with_the_gradient_evaluator() {
        // evaluate_batch_with_hessian must reproduce the same values and
        // gradient evaluate_batch_with_gradient already produces (checked
        // against finite differences above), not a second, independent, and
        // possibly inconsistent implementation of them.
        let molecule = Molecule::new(
            "2
CO
C 0.0 0.0 0.0
O 0.0 0.0 1.128
",
        )
        .basis("def2-svp");
        let basis = PreparedAoBasis::new(&molecule, RhfBasisRepresentation::Spherical).unwrap();
        let (x, y, z, weights, owners) = sample_points();
        let batch = MolecularGridBatch {
            x: &x,
            y: &y,
            z: &z,
            weights: &weights,
            owners: &owners,
        };

        let with_gradient = basis.evaluate_batch_with_gradient(batch);
        let with_hessian = basis.evaluate_batch_with_hessian(batch);

        // Hessian evaluation may omit tails bounded below 1e-18. Sharing
        // normalized radial sums also changes floating-point association:
        // allow roundoff, not a change to the physical screening bound.
        let agrees = |a: &f64, b: &f64| {
            (a - b).abs() <= 1e-18 + 32.0 * f64::EPSILON * a.abs().max(b.abs()).max(1.0)
        };
        assert!(with_gradient
            .values
            .iter()
            .zip(&with_hessian.values)
            .all(|(a, b)| agrees(a, b)));
        for axis in 0..3 {
            assert!(with_gradient.gradient[axis]
                .iter()
                .zip(&with_hessian.gradient[axis])
                .all(|(a, b)| agrees(a, b)));
        }
        // Symmetry of the Hessian is a structural identity of the storage
        // convention itself (each entry already stands for both orderings of
        // its axis pair), so this checks that the convention was honored
        // consistently rather than re-deriving anything.
        for a in 0..3 {
            for b in 0..3 {
                assert_eq!(
                    with_hessian.hessian_component(a, b),
                    with_hessian.hessian_component(b, a)
                );
            }
        }
    }
}
