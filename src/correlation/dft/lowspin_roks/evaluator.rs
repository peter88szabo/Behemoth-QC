//! The low-spin ROKS energy functional and its exact orbital gradient.
//!
//! This is the *physics* layer shared by every solver. It owns no convergence
//! logic: given a common orbital matrix it returns the weighted-microstate
//! energy, the shell-specific generalized Fock matrices, and the exact
//! derivative of the energy with respect to every nonredundant orbital
//! rotation. Solvers (`sgm`, and later `generalized_fock_diis`) drive it.
//!
//! Keeping the functional in one place is what makes cross-solver agreement a
//! genuine test rather than a tautology: two solvers that converge to the same
//! zero of the *same* gradient expression are checking each other's numerics,
//! not each other's physics.
//!
//! # Conventions
//!
//! Densities here are strictly *single-spin* (`N_sigma = Tr[P^sigma S]`), never
//! the factor-of-two closed-shell convention. The microstate densities for the
//! two-open-orbital case are
//!
//! ```text
//!   P_M^alpha = P_c + P_a,   P_M^beta = P_c + P_b,
//!   P_T^alpha = P_c + P_a + P_b,   P_T^beta = P_c,
//! ```
//!
//! and in general each open orbital contributes its projector to exactly one
//! spin channel per microstate. Every microstate therefore shares the same
//! *total* density `2 P_c + sum_p P_p`, which is why the Coulomb matrix and all
//! spin-independent one-electron terms are identical across microstates -- an
//! optimization this module deliberately exploits by letting the underlying
//! builder see the common total density.

use anyhow::{bail, Context, Result};
use ndarray::{Array2, Axis};

use super::spec::{RoksStateSpec, ShellClass};

/// One microstate's fixed-density build, plus the bookkeeping needed to
/// combine it.
#[derive(Clone, Debug)]
pub struct MicrostateBuild {
    /// Weight this determinant carries in the energy expression.
    pub weight: f64,
    /// Electronic energy (no nuclear repulsion; that is added once).
    pub electronic_energy: f64,
    /// Generalized Kohn--Sham matrix for the alpha channel.
    pub alpha_fock: Array2<f64>,
    /// Generalized Kohn--Sham matrix for the beta channel.
    pub beta_fock: Array2<f64>,
}

/// A complete ROKS evaluation at one set of common orbitals.
#[derive(Clone, Debug)]
pub struct RoksEvaluation {
    /// Total ROKS energy, including nuclear repulsion.
    pub energy: f64,
    /// Shell-specific generalized Fock matrix, in the AO basis, one per
    /// occupied shell class. Index 0 is the closed shell; index `1 + k` is
    /// open orbital `k`. Virtuals have no shell operator of their own.
    pub shell_focks: Vec<Array2<f64>>,
    /// Nonredundant orbital-rotation gradient entries.
    pub orbital_gradient: Vec<OrbitalGradientEntry>,
    /// The individual microstate builds, retained for diagnostics and for the
    /// gradient machinery.
    pub microstates: Vec<MicrostateBuild>,
}

/// One nonredundant orbital-rotation derivative.
#[derive(Clone, Copy, Debug)]
pub struct OrbitalGradientEntry {
    /// Row orbital index.
    pub p: usize,
    /// Column orbital index.
    pub q: usize,
    /// `dE/dkappa_pq`.
    pub value: f64,
}

impl RoksEvaluation {
    /// Largest absolute nonredundant orbital-gradient component; the primary
    /// convergence measure, and the quantity every solver must drive to zero.
    pub fn max_abs_gradient(&self) -> f64 {
        self.orbital_gradient
            .iter()
            .map(|entry| entry.value.abs())
            .fold(0.0, f64::max)
    }

    /// `Delta = ||g||^2`, the square-gradient objective minimized by SGM.
    pub fn square_gradient(&self) -> f64 {
        self.orbital_gradient
            .iter()
            .map(|entry| entry.value * entry.value)
            .sum()
    }

    /// The gradient as a plain vector, in the fixed order produced by
    /// [`nonredundant_pairs`].
    pub fn gradient_vector(&self) -> Vec<f64> {
        self.orbital_gradient
            .iter()
            .map(|entry| entry.value)
            .collect()
    }
}

/// Index of the shell-Fock matrix belonging to a shell class, if it has one.
fn shell_fock_index(class: ShellClass) -> Option<usize> {
    match class {
        ShellClass::Closed => Some(0),
        ShellClass::Open(index) => Some(1 + index),
        ShellClass::Virtual => None,
    }
}

/// Single-spin AO projector `c c^T` for one orbital column.
fn orbital_projector(orbitals: &Array2<f64>, column: usize) -> Array2<f64> {
    let vector = orbitals.column(column);
    let n = vector.len();
    let mut projector = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            projector[(i, j)] = vector[i] * vector[j];
        }
    }
    projector
}

/// Builds the alpha/beta single-spin AO densities of one microstate from the
/// common spatial orbitals.
///
/// The closed shell contributes to both channels; every open orbital
/// contributes to exactly one, chosen by the microstate's spin assignment.
pub fn microstate_densities(
    orbitals: &Array2<f64>,
    spec: &RoksStateSpec,
    microstate_index: usize,
) -> Result<(Array2<f64>, Array2<f64>)> {
    let microstate = spec
        .microstates
        .get(microstate_index)
        .context("microstate index out of range")?;
    let aos = orbitals.len_of(Axis(0));
    if orbitals.len_of(Axis(1)) < spec.closed + spec.open {
        bail!(
            "the orbital matrix has {} columns but the state needs {}",
            orbitals.len_of(Axis(1)),
            spec.closed + spec.open
        );
    }
    let mut alpha = Array2::<f64>::zeros((aos, aos));
    let mut beta = Array2::<f64>::zeros((aos, aos));
    for closed in 0..spec.closed {
        let projector = orbital_projector(orbitals, closed);
        alpha += &projector;
        beta += &projector;
    }
    for open in 0..spec.open {
        let projector = orbital_projector(orbitals, spec.closed + open);
        if microstate.open_alpha[open] {
            alpha += &projector;
        } else {
            beta += &projector;
        }
    }
    Ok((alpha, beta))
}

/// Combines microstate builds into the shell-specific generalized Fock
/// matrices, using the occupation-rule form
///
/// ```text
///   F_p = sum_L w_L ( n_{p,alpha}^L F_L^alpha + n_{p,beta}^L F_L^beta ).
/// ```
///
/// Writing it this way, rather than hard-coding the published per-shell
/// expressions, is what removes the `a`/`b` labelling ambiguity between
/// papers: different sources assign the two open orbitals to opposite spin
/// channels, so their printed `F^a`/`F^b` appear interchanged. The occupation
/// rule cannot disagree with itself.
///
/// For the two-open-orbital singlet this reproduces exactly
/// `F_c = 2F_M^a + 2F_M^b - F_T^a - F_T^b`, `F_a = 2F_M^a - F_T^a`, and
/// `F_b = 2F_M^b - F_T^a` -- verified by a test in this module.
pub fn shell_focks(builds: &[MicrostateBuild], spec: &RoksStateSpec) -> Result<Vec<Array2<f64>>> {
    if builds.len() != spec.microstates.len() {
        bail!("microstate build count does not match the state specification");
    }
    let dimension = builds
        .first()
        .context("low-spin ROKS needs at least one microstate")?
        .alpha_fock
        .raw_dim();
    let mut focks = vec![Array2::<f64>::zeros(dimension); 1 + spec.open];
    for (build, microstate) in builds.iter().zip(spec.microstates.iter()) {
        // A closed orbital is occupied in both spin channels of every
        // microstate, so both occupation factors are one.
        let closed = &mut focks[0];
        closed.scaled_add(build.weight, &build.alpha_fock);
        closed.scaled_add(build.weight, &build.beta_fock);
        for open in 0..spec.open {
            let target = &mut focks[1 + open];
            let alpha_occupation = microstate.open_occupation(open, true);
            let beta_occupation = microstate.open_occupation(open, false);
            if alpha_occupation != 0.0 {
                target.scaled_add(build.weight * alpha_occupation, &build.alpha_fock);
            }
            if beta_occupation != 0.0 {
                target.scaled_add(build.weight * beta_occupation, &build.beta_fock);
            }
        }
    }
    Ok(focks)
}

/// Every nonredundant orbital-rotation pair `(p, q)` for this state.
///
/// Only rotations between *different* occupation classes change the energy:
/// mixing two closed orbitals, or two virtuals, leaves every microstate
/// density -- and hence the energy -- untouched. Rotations between the two open
/// orbitals *are* nonredundant (they change the spin densities even though they
/// preserve the total density), and are exactly the ones that can produce an
/// artificial state with large ground-state overlap, so they are retained.
pub fn nonredundant_pairs(spec: &RoksStateSpec, orbital_count: usize) -> Vec<(usize, usize)> {
    let classes = spec.shell_classes(orbital_count);
    let mut pairs = Vec::new();
    for p in 0..orbital_count {
        for q in 0..p {
            let different_class = match (classes[p], classes[q]) {
                (ShellClass::Closed, ShellClass::Closed) => false,
                (ShellClass::Virtual, ShellClass::Virtual) => false,
                (left, right) => left != right,
            };
            if different_class {
                pairs.push((p, q));
            }
        }
    }
    pairs
}

/// Exact derivative of the ROKS energy with respect to each nonredundant
/// orbital rotation,
///
/// ```text
///   g_pq = 2 [ (F_{A(p)}^MO)_{qp} - (F_{A(q)}^MO)_{pq} ],
/// ```
///
/// with `F^MO = C^T F^AO C` and `A(p)` the shell class of orbital `p`. A
/// virtual orbital has no shell operator, so its term drops out.
///
/// This expression -- not any particular SCF operator -- is the definition of
/// correctness for this module: every solver must converge to `g_pq = 0`.
pub fn orbital_gradient(
    orbitals: &Array2<f64>,
    focks: &[Array2<f64>],
    spec: &RoksStateSpec,
) -> Result<Vec<OrbitalGradientEntry>> {
    let orbital_count = orbitals.len_of(Axis(1));
    let classes = spec.shell_classes(orbital_count);
    // Transform each shell operator to the MO basis once, rather than per pair.
    let mo_focks = focks
        .iter()
        .map(|fock| orbitals.t().dot(fock).dot(orbitals))
        .collect::<Vec<_>>();
    let mut gradient = Vec::new();
    for (p, q) in nonredundant_pairs(spec, orbital_count) {
        let from_p = shell_fock_index(classes[p])
            .map(|index| mo_focks[index][(q, p)])
            .unwrap_or(0.0);
        let from_q = shell_fock_index(classes[q])
            .map(|index| mo_focks[index][(p, q)])
            .unwrap_or(0.0);
        gradient.push(OrbitalGradientEntry {
            p,
            q,
            value: 2.0 * (from_p - from_q),
        });
    }
    Ok(gradient)
}

/// Assembles a full evaluation from already-computed microstate builds.
///
/// Split out from the density/Fock construction so it can be unit tested
/// against hand-built matrices with no integrals, grid, or SCF involved.
pub fn assemble(
    orbitals: &Array2<f64>,
    spec: &RoksStateSpec,
    builds: Vec<MicrostateBuild>,
    nuclear_repulsion: f64,
) -> Result<RoksEvaluation> {
    // sum_L w_L = 1 by construction, so nuclear repulsion enters once.
    let electronic = builds
        .iter()
        .map(|build| build.weight * build.electronic_energy)
        .sum::<f64>();
    let focks = shell_focks(&builds, spec)?;
    let gradient = orbital_gradient(orbitals, &focks, spec)?;
    Ok(RoksEvaluation {
        energy: nuclear_repulsion + electronic,
        shell_focks: focks,
        orbital_gradient: gradient,
        microstates: builds,
    })
}

/// Exponentiates an antisymmetric orbital-rotation generator built from a
/// gradient-shaped step, returning `exp(-kappa)`.
///
/// The orbitals are parameterized as `C(kappa) = C_0 exp(-kappa)` with
/// `kappa^T = -kappa`, restricted to the nonredundant blocks. A scaled
/// Taylor/squaring series is used rather than an eigendecomposition: the steps
/// taken by the solvers here are small, and this keeps the update exactly
/// orthogonal to machine precision without pulling in a complex eigensolver.
pub fn rotation_from_step(
    step: &[f64],
    pairs: &[(usize, usize)],
    orbital_count: usize,
) -> Result<Array2<f64>> {
    if step.len() != pairs.len() {
        bail!(
            "orbital-rotation step has {} entries but {} nonredundant pairs exist",
            step.len(),
            pairs.len()
        );
    }
    let mut kappa = Array2::<f64>::zeros((orbital_count, orbital_count));
    for (value, (p, q)) in step.iter().zip(pairs.iter()) {
        kappa[(*p, *q)] += *value;
        kappa[(*q, *p)] -= *value;
    }
    // exp(-kappa) via scaling-and-squaring on a truncated Taylor series.
    let norm = kappa
        .iter()
        .map(|value| value.abs())
        .fold(0.0f64, f64::max)
        .max(f64::MIN_POSITIVE);
    let squarings = ((norm / 0.05).log2().ceil().max(0.0) as u32).min(30);
    let scale = 1.0 / f64::from(1u32 << squarings);
    let scaled = kappa.mapv(|value| -value * scale);
    let mut term = Array2::<f64>::eye(orbital_count);
    let mut result = Array2::<f64>::eye(orbital_count);
    for order in 1..=18u32 {
        term = term.dot(&scaled) / f64::from(order);
        result += &term;
    }
    for _ in 0..squarings {
        result = result.dot(&result);
    }
    Ok(result)
}

/// Determinant via partial-pivot Gaussian elimination, for the small
/// occupied-space overlap matrices used as state-identity diagnostics
/// throughout this module (e.g. [`generalized_fock_diis::ground_state_overlap`],
/// and the occupied-subspace collapse guard in [`bfgs`]).
///
/// Shared in one place rather than duplicated per solver: an earlier,
/// duplicated version of this swapped row *view bindings* rather than the
/// underlying matrix data during pivoting (`std::mem::swap` on
/// `multi_slice_mut` views is a no-op on the data it views), silently
/// disabling pivoting. Fixed here with an explicit element-by-element swap.
///
/// [`generalized_fock_diis::ground_state_overlap`]: super::generalized_fock_diis::ground_state_overlap
/// [`bfgs`]: super::bfgs
pub(super) fn determinant(matrix: &Array2<f64>) -> Result<f64> {
    let n = matrix.len_of(Axis(0));
    if matrix.len_of(Axis(1)) != n {
        bail!("determinant requires a square matrix");
    }
    let mut working = matrix.clone();
    let mut sign = 1.0f64;
    for column in 0..n {
        let mut pivot_row = column;
        let mut pivot_value = working[(column, column)].abs();
        for row in (column + 1)..n {
            let value = working[(row, column)].abs();
            if value > pivot_value {
                pivot_row = row;
                pivot_value = value;
            }
        }
        if pivot_value < 1.0e-300 {
            return Ok(0.0);
        }
        if pivot_row != column {
            for col in 0..n {
                let temp = working[(column, col)];
                working[(column, col)] = working[(pivot_row, col)];
                working[(pivot_row, col)] = temp;
            }
            sign = -sign;
        }
        for row in (column + 1)..n {
            let factor = working[(row, column)] / working[(column, column)];
            if factor == 0.0 {
                continue;
            }
            for col2 in column..n {
                working[(row, col2)] -= factor * working[(column, col2)];
            }
        }
    }
    let mut det = sign;
    for i in 0..n {
        det *= working[(i, i)];
    }
    Ok(det)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;

    fn labelled(value: f64, dimension: usize) -> Array2<f64> {
        // A distinguishable, asymmetric-in-value but symmetric matrix, so that
        // linear-combination bookkeeping errors are visible.
        let mut matrix = Array2::<f64>::zeros((dimension, dimension));
        for i in 0..dimension {
            for j in 0..dimension {
                matrix[(i, j)] = value * (1.0 + (i * dimension + j) as f64);
            }
        }
        // Symmetrize; a generalized Fock matrix is symmetric in a real basis.
        let transposed = matrix.t().to_owned();
        (matrix + transposed) * 0.5
    }

    #[test]
    fn shell_focks_reproduce_the_published_two_orbital_singlet_expressions() {
        // The whole point of the occupation-rule form: it must reproduce
        // F_c = 2F_M^a + 2F_M^b - F_T^a - F_T^b
        // F_a = 2F_M^a - F_T^a
        // F_b = 2F_M^b - F_T^a
        // without those expressions appearing anywhere in the source.
        let spec = RoksStateSpec::two_orbital_singlet(1).unwrap();
        // `two_orbital_singlet` folds the two mixed determinants together, so
        // the deduplicated M build carries weight 2 and T carries -1.
        let (mixed, triplet) = (0usize, 1usize);
        assert!((spec.microstates[mixed].weight - 2.0).abs() < 1.0e-12);
        assert!((spec.microstates[triplet].weight + 1.0).abs() < 1.0e-12);

        let dimension = 3;
        let fm_alpha = labelled(1.0, dimension);
        let fm_beta = labelled(2.0, dimension);
        let ft_alpha = labelled(3.0, dimension);
        let ft_beta = labelled(5.0, dimension);
        let builds = vec![
            MicrostateBuild {
                weight: spec.microstates[mixed].weight,
                electronic_energy: 0.0,
                alpha_fock: fm_alpha.clone(),
                beta_fock: fm_beta.clone(),
            },
            MicrostateBuild {
                weight: spec.microstates[triplet].weight,
                electronic_energy: 0.0,
                alpha_fock: ft_alpha.clone(),
                beta_fock: ft_beta.clone(),
            },
        ];
        let focks = shell_focks(&builds, &spec).unwrap();

        let expected_closed = &(&fm_alpha * 2.0) + &(&fm_beta * 2.0) - &ft_alpha - &ft_beta;
        let deviation = (&focks[0] - &expected_closed)
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            deviation < 1.0e-12,
            "closed shell Fock mismatch: {deviation}"
        );

        // Which of the two open orbitals is alpha in the mixed determinant is
        // a labelling choice, and different papers make it differently -- the
        // exact ambiguity the occupation-rule form exists to remove. So read
        // the assignment out of the spec instead of assuming it. In T both
        // open orbitals are alpha, so both open shells subtract F_T^alpha.
        for open in 0..2 {
            let mixed_is_alpha = spec.microstates[mixed].open_alpha[open];
            assert!(
                spec.microstates[triplet].open_alpha[open],
                "the M_S = 1 triplet must carry alpha in both open orbitals"
            );
            let mixed_channel = if mixed_is_alpha { &fm_alpha } else { &fm_beta };
            let expected = &(mixed_channel * 2.0) - &ft_alpha;
            let deviation = (&focks[1 + open] - &expected)
                .iter()
                .map(|v| v.abs())
                .fold(0.0, f64::max);
            assert!(
                deviation < 1.0e-12,
                "open orbital {open} (mixed spin alpha={mixed_is_alpha}) mismatch: {deviation}"
            );
        }

        // And the two open orbitals must genuinely differ: one takes the alpha
        // channel of M, the other the beta channel. If both came out the same
        // the occupation bookkeeping would have collapsed.
        assert_ne!(
            spec.microstates[mixed].open_alpha[0], spec.microstates[mixed].open_alpha[1],
            "the mixed determinant must put one open orbital in each spin channel"
        );
    }

    #[test]
    fn microstate_densities_share_one_total_density() {
        // The defining structural property: all microstates have the same
        // total density but different spin densities. Validation item 1 of the
        // implementation notes.
        let spec = RoksStateSpec::new(1, 2, 0, false).unwrap();
        let orbitals = arr2(&[
            [0.6, 0.3, -0.5, 0.2],
            [0.4, -0.7, 0.1, 0.5],
            [0.5, 0.2, 0.7, -0.4],
            [0.3, 0.6, 0.4, 0.7],
        ]);
        let mut reference: Option<Array2<f64>> = None;
        for index in 0..spec.microstates.len() {
            let (alpha, beta) = microstate_densities(&orbitals, &spec, index).unwrap();
            let total = &alpha + &beta;
            match &reference {
                None => reference = Some(total),
                Some(first) => {
                    let deviation = (&total - first).iter().map(|v| v.abs()).fold(0.0, f64::max);
                    assert!(
                        deviation < 1.0e-13,
                        "microstate {index} changed the total density by {deviation}"
                    );
                }
            }
            // But the spin density must differ between M and T.
            assert!(alpha
                .iter()
                .zip(beta.iter())
                .any(|(a, b)| (a - b).abs() > 1.0e-9));
        }
    }

    #[test]
    fn nonredundant_pairs_exclude_closed_closed_and_virtual_virtual() {
        let spec = RoksStateSpec::new(2, 2, 0, true).unwrap();
        let pairs = nonredundant_pairs(&spec, 6);
        let classes = spec.shell_classes(6);
        assert!(!pairs.is_empty());
        for (p, q) in &pairs {
            assert_ne!(
                (classes[*p], classes[*q]),
                (ShellClass::Closed, ShellClass::Closed)
            );
            assert_ne!(
                (classes[*p], classes[*q]),
                (ShellClass::Virtual, ShellClass::Virtual)
            );
        }
        // The two open orbitals must be a retained, nonredundant pair.
        assert!(pairs.contains(&(3, 2)));
        // Closed-closed and virtual-virtual must be absent.
        assert!(!pairs.contains(&(1, 0)));
        assert!(!pairs.contains(&(5, 4)));
    }

    #[test]
    fn rotation_from_step_is_orthogonal_and_reduces_to_identity_at_zero() {
        let spec = RoksStateSpec::new(1, 2, 0, true).unwrap();
        let pairs = nonredundant_pairs(&spec, 4);
        let identity = rotation_from_step(&vec![0.0; pairs.len()], &pairs, 4).unwrap();
        let deviation = (&identity - &Array2::<f64>::eye(4))
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(deviation < 1.0e-14);

        let step = (0..pairs.len())
            .map(|index| 0.05 * (index as f64 + 1.0))
            .collect::<Vec<_>>();
        let rotation = rotation_from_step(&step, &pairs, 4).unwrap();
        let product = rotation.t().dot(&rotation);
        let orthogonality = (&product - &Array2::<f64>::eye(4))
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            orthogonality < 1.0e-13,
            "rotation was not orthogonal: {orthogonality}"
        );
    }

    #[test]
    fn rotation_stays_orthogonal_for_a_large_step() {
        // Scaling-and-squaring must keep the update exactly orthogonal even
        // when a solver proposes an aggressive step.
        let spec = RoksStateSpec::new(1, 2, 0, true).unwrap();
        let pairs = nonredundant_pairs(&spec, 4);
        let step = vec![1.7; pairs.len()];
        let rotation = rotation_from_step(&step, &pairs, 4).unwrap();
        let product = rotation.t().dot(&rotation);
        let orthogonality = (&product - &Array2::<f64>::eye(4))
            .iter()
            .map(|v| v.abs())
            .fold(0.0, f64::max);
        assert!(
            orthogonality < 1.0e-12,
            "large-step rotation was not orthogonal: {orthogonality}"
        );
    }

    #[test]
    fn orbital_gradient_vanishes_when_every_shell_operator_is_the_same_diagonal() {
        // If all shell operators coincide and are diagonal in the MO basis,
        // every g_pq = 2[(F)_qp - (F)_pq] = 0 by symmetry. This is the
        // cheapest nontrivial check that the index convention is consistent.
        let spec = RoksStateSpec::new(1, 2, 0, true).unwrap();
        let orbitals = Array2::<f64>::eye(4);
        let mut diagonal = Array2::<f64>::zeros((4, 4));
        for i in 0..4 {
            diagonal[(i, i)] = (i as f64) + 0.5;
        }
        let focks = vec![diagonal.clone(), diagonal.clone(), diagonal];
        let gradient = orbital_gradient(&orbitals, &focks, &spec).unwrap();
        assert!(!gradient.is_empty());
        for entry in gradient {
            assert!(
                entry.value.abs() < 1.0e-14,
                "g[{},{}] = {}",
                entry.p,
                entry.q,
                entry.value
            );
        }
    }
}
