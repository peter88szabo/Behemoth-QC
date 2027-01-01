//! Electronegativity-equilibration (EEQ) atomic partial charges.
//!
//! This is the EEQ2019 charge model of Caldeweyher and coworkers, the same
//! model DFT-D4 uses to make its atomic polarizabilities charge dependent
//! (J. Chem. Phys. 150, 154122 (2019), doi:10.1063/1.5090222). Reference
//! implementations: the `multicharge` library that `dftd4` links against, and
//! the standalone copy in `xtb/src/xtb/eeq.f90` plus
//! `xtb/src/coulomb/gaussian.f90`, from which the formulas and parameters
//! here were taken.
//!
//! # Model
//!
//! Charges follow from minimizing an isotropic-charge electrostatic energy
//! functional subject to conservation of total charge, which gives one
//! symmetric linear system of dimension `natoms + 1`:
//!
//! ```text
//!   / A   1 \ / q      \     / -chi_i + k_i sqrt(CN_i) \
//!   |       | |        |  =  |                         |
//!   \ 1^T 0 / \ lambda /     \        q_total          /
//! ```
//!
//! where the last row/column and the Lagrange multiplier `lambda` (the
//! molecular electronegativity) enforce `sum_i q_i = q_total`. The Coulomb
//! block uses Gaussian-smeared, not point, charges:
//!
//! ```text
//!   A_ij = erf(gamma_ij R_ij) / R_ij ,  gamma_ij = 1/sqrt(a_i^2 + a_j^2)
//!   A_ii = eta_i + sqrt(2/pi) / a_i
//! ```
//!
//! The `sqrt(2/pi)/a_i` self term is the finite self-energy of one Gaussian
//! charge distribution of width `a_i`, and `eta_i` is the element's chemical
//! hardness. Note the diagonal is *not* a limit of the off-diagonal formula:
//! `erf(gamma R)/R` at `R -> 0` gives `2 gamma/sqrt(pi)`, which for the
//! self-pair `gamma_ii = 1/(a_i sqrt(2))` is exactly the same
//! `sqrt(2/pi)/a_i` — the two expressions agree, but the code keeps them
//! separate to avoid a 0/0.
//!
//! # Coordination number
//!
//! The right-hand side is driven by an error-function coordination number
//! with a smooth cap. This is deliberately *not* the same coordination
//! number DFT-D4 later uses to weight its reference systems: xtb computes an
//! `erf`-type CN capped at 8 for the charges and a separate covalent CN for
//! the dispersion reference weighting (see `xtb/src/peeq_module.f90`, which
//! calls `getCoordinationNumber(..., cnType%erf, ...)` followed by
//! `cutCoordinationNumber(..., maxCN=8.0)` before `getENCharges`, and only
//! then recomputes a `cnType%cov` CN for D4). Conflating the two is an easy
//! and silent source of wrong charges.

use std::sync::OnceLock;

mod hessian;
pub(crate) use hessian::charge_hessian_response;

use anyhow::{bail, Context, Result};
use ndarray::{Array1, Array2};
use serde::Deserialize;

use crate::dispersion::dft_d3::covalent_radius;
use crate::molecule::Molecule;
use crate::numeric::erf::{erf, erf_derivative};
use crate::numeric::linalg::solve_linear_system_array2;

/// Steepness of the error-function counting function (`kn` in xtb).
const CN_STEEPNESS: f64 = 7.5;

/// Smooth ceiling applied to the EEQ coordination number (`maxCN` in xtb).
const CN_MAXIMUM: f64 = 8.0;

/// Squared distance beyond which a pair no longer contributes to the CN
/// (`cnthr` in xtb, in bohr^2 — 40 bohr).
const CN_CUTOFF_SQUARED: f64 = 1600.0;

/// Guard keeping `sqrt(CN)` differentiable at CN = 0 (`1.0e-14` in xtb).
const CN_REGULARIZATION: f64 = 1.0e-14;

#[derive(Debug, Deserialize)]
struct Eeq2019Parameters {
    maximum_atomic_number: usize,
    electronegativity: Vec<f64>,
    hardness: Vec<f64>,
    cn_scaling: Vec<f64>,
    charge_width: Vec<f64>,
}

fn parameters() -> Result<&'static Eeq2019Parameters> {
    static PARAMETERS: OnceLock<Result<Eeq2019Parameters, String>> = OnceLock::new();
    PARAMETERS
        .get_or_init(|| {
            let raw = include_str!("data/eeq2019.json");
            let parsed: Eeq2019Parameters =
                serde_json::from_str(raw).map_err(|error| error.to_string())?;
            let expected = parsed.maximum_atomic_number;
            for (name, values) in [
                ("electronegativity", &parsed.electronegativity),
                ("hardness", &parsed.hardness),
                ("cn_scaling", &parsed.cn_scaling),
                ("charge_width", &parsed.charge_width),
            ] {
                if values.len() != expected {
                    return Err(format!(
                        "EEQ parameter array `{name}` has {} entries, expected {expected}",
                        values.len()
                    ));
                }
            }
            Ok(parsed)
        })
        .as_ref()
        .map_err(|error| anyhow::anyhow!("failed to load EEQ2019 parameters: {error}"))
}

/// Converged EEQ charge distribution.
#[derive(Clone, Debug)]
pub struct EeqResult {
    /// Atomic partial charges (electrons), summing to the molecular charge.
    pub charges: Vec<f64>,
    /// Isotropic electrostatic energy of the equilibrated charges (Hartree).
    pub energy: f64,
    /// Capped error-function coordination numbers the charges were built from.
    pub coordination_numbers: Vec<f64>,
    /// Lagrange multiplier of the charge constraint, i.e. the molecular
    /// electronegativity (Hartree/e).
    pub electronegativity: f64,
}

/// Error-function coordination numbers, before the smooth ceiling.
///
/// `CN_i = sum_{j != i} 1/2 (1 + erf(-k (R_ij - R_ij^cov)/R_ij^cov))`. Kept
/// separate from the public, capped [`coordination_numbers`] because the
/// charge gradient needs the ceiling's own chain-rule factor, which is a
/// function of this raw value (see [`cn_ceiling_derivative`]).
fn raw_coordination_numbers(molecule: &Molecule) -> Result<Vec<f64>> {
    let natoms = molecule.atom.len();
    let mut radii = Vec::with_capacity(natoms);
    for atom in &molecule.atom {
        radii.push(
            covalent_radius(atom.nproton as usize)
                .with_context(|| format!("no covalent radius for element {}", atom.element))?,
        );
    }

    let mut cn = vec![0.0f64; natoms];
    for i in 0..natoms {
        for j in 0..i {
            let separation_squared = squared_distance(molecule, i, j);
            if separation_squared > CN_CUTOFF_SQUARED {
                continue;
            }
            let separation = separation_squared.sqrt();
            let reference = radii[i] + radii[j];
            let count = 0.5 * (1.0 + erf(-CN_STEEPNESS * (separation - reference) / reference));
            cn[i] += count;
            cn[j] += count;
        }
    }
    Ok(cn)
}

/// Smooth ceiling applied to a raw coordination number.
fn apply_cn_ceiling(raw: f64) -> f64 {
    let ceiling = CN_MAXIMUM.exp();
    (1.0 + ceiling).ln() - (1.0 + (CN_MAXIMUM - raw).exp()).ln()
}

/// `d(capped CN)/d(raw CN)` for the same smooth ceiling.
fn cn_ceiling_derivative(raw: f64) -> f64 {
    1.0 / (1.0 + (raw - CN_MAXIMUM).exp())
}

/// Error-function coordination numbers with the smooth ceiling applied.
///
/// `CN_i = sum_{j != i} 1/2 (1 + erf(-k (R_ij - R_ij^cov)/R_ij^cov))`, then
/// `CN_i <- ln(1 + e^cut) - ln(1 + e^(cut - CN_i))`, which leaves small CNs
/// essentially untouched while saturating large ones near `cut`.
pub fn coordination_numbers(molecule: &Molecule) -> Result<Vec<f64>> {
    Ok(raw_coordination_numbers(molecule)?
        .into_iter()
        .map(apply_cn_ceiling)
        .collect())
}

/// Validates atomic numbers and returns each atom's 0-based species index
/// into the EEQ2019 parameter tables.
fn eeq_species(molecule: &Molecule, params: &Eeq2019Parameters) -> Result<Vec<usize>> {
    let mut species = Vec::with_capacity(molecule.atom.len());
    for atom in &molecule.atom {
        let z = atom.nproton as usize;
        if z == 0 || z > params.maximum_atomic_number {
            bail!(
                "the EEQ2019 charge model covers elements 1-{} but got {} (Z = {z})",
                params.maximum_atomic_number,
                atom.element
            );
        }
        species.push(z - 1);
    }
    Ok(species)
}

/// Builds the symmetric `(natoms+1) x (natoms+1)` EEQ Coulomb matrix (the
/// trailing row/column is the charge-conservation constraint). Shared by
/// [`eeq_charges`] and [`eeq_charge_gradient`] so the two can never see
/// different matrices for the same geometry.
fn build_eeq_matrix(
    molecule: &Molecule,
    params: &Eeq2019Parameters,
    species: &[usize],
) -> Array2<f64> {
    let natoms = molecule.atom.len();
    let dimension = natoms + 1;
    let mut matrix = Array2::<f64>::zeros((dimension, dimension));
    for i in 0..natoms {
        let width_i = params.charge_width[species[i]];
        for j in 0..i {
            let width_j = params.charge_width[species[j]];
            let separation = squared_distance(molecule, i, j).sqrt();
            let gamma = 1.0 / (width_i * width_i + width_j * width_j).sqrt();
            let coulomb = erf(gamma * separation) / separation;
            matrix[(i, j)] = coulomb;
            matrix[(j, i)] = coulomb;
        }
        matrix[(i, i)] =
            params.hardness[species[i]] + (2.0 / std::f64::consts::PI).sqrt() / width_i;
        matrix[(i, dimension - 1)] = 1.0;
        matrix[(dimension - 1, i)] = 1.0;
    }
    matrix[(dimension - 1, dimension - 1)] = 0.0;
    matrix
}

/// Solves the EEQ2019 charge-equilibration problem for `molecule`.
///
/// The molecular charge constraint is taken from `molecule.charge`.
pub fn eeq_charges(molecule: &Molecule) -> Result<EeqResult> {
    let natoms = molecule.atom.len();
    if natoms == 0 {
        bail!("cannot equilibrate charges for an empty molecule");
    }
    let params = parameters()?;
    let species = eeq_species(molecule, params)?;
    let cn = coordination_numbers(molecule)?;
    let dimension = natoms + 1;
    let matrix = build_eeq_matrix(molecule, params, &species);
    let mut rhs = Array1::<f64>::zeros(dimension);
    for i in 0..natoms {
        // -chi + k sqrt(CN); written as k * CN / sqrt(CN) to match the
        // reference implementation's regularization at CN -> 0 exactly.
        let scaling = params.cn_scaling[species[i]] / (cn[i].sqrt() + CN_REGULARIZATION);
        rhs[i] = -params.electronegativity[species[i]] + scaling * cn[i];
    }
    rhs[dimension - 1] = molecule.charge as f64;

    let solution = solve_linear_system_array2(&matrix, &rhs)
        .context("the EEQ charge-equilibration linear system could not be solved")?;

    // E = q^T (1/2 A q - x), evaluated over the full constrained system so
    // that the Lagrange multiplier's contribution cancels as it should.
    let mut energy = 0.0;
    for i in 0..dimension {
        let mut row = 0.0;
        for j in 0..dimension {
            row += matrix[(i, j)] * solution[j];
        }
        energy += solution[i] * (0.5 * row - rhs[i]);
    }

    Ok(EeqResult {
        charges: solution.iter().take(natoms).copied().collect(),
        energy,
        coordination_numbers: cn,
        electronegativity: solution[dimension - 1],
    })
}

/// `d/d(capped CN_i)` of the EEQ right-hand side's `k_i sqrt(CN_i)` term,
/// written (as the energy code does) as `k_i CN_i / (sqrt(CN_i) + eps)` so
/// the two stay exactly consistent, including the `eps` regularization at
/// `CN_i -> 0`.
fn eeq_rhs_derivative_wrt_capped_cn(k: f64, capped_cn: f64) -> f64 {
    let sqrt_cn = capped_cn.max(0.0).sqrt();
    let denom = sqrt_cn + CN_REGULARIZATION;
    // `capped_cn * (0.5 / sqrt_cn)` rewritten as `0.5 * sqrt_cn` to stay
    // finite (and correctly -> 0) at capped_cn = 0 instead of a 0 * inf.
    let half_sqrt_cn = 0.5 * sqrt_cn;
    k * (denom - half_sqrt_cn) / (denom * denom)
}

/// Adds the Cartesian gradient transmitted through every atom's *raw*
/// (uncapped) EEQ coordination number to an existing gradient, given a
/// per-atom weight already carrying every other factor in the chain (the
/// downstream derivative, the adjoint solve, and the ceiling's own
/// chain-rule factor -- see [`eeq_charge_gradient`]).
///
/// Structurally identical to [`crate::dispersion::dft_d3::D3Model`]'s own
/// `add_coordination_gradient` (same pairwise, symmetric-accumulation
/// pattern), just for this module's erf-counted CN instead of D3's
/// logistic one.
fn add_raw_coordination_gradient(
    molecule: &Molecule,
    weights: &[f64],
    gradient: &mut [[f64; 3]],
) -> Result<()> {
    let natoms = molecule.atom.len();
    if weights.len() != natoms || gradient.len() != natoms {
        bail!("EEQ coordination-gradient dimensions do not match the molecule");
    }
    let mut radii = Vec::with_capacity(natoms);
    for atom in &molecule.atom {
        radii.push(
            covalent_radius(atom.nproton as usize)
                .with_context(|| format!("no covalent radius for element {}", atom.element))?,
        );
    }
    for i in 0..natoms {
        for j in 0..i {
            let separation_squared = squared_distance(molecule, i, j);
            if separation_squared > CN_CUTOFF_SQUARED || separation_squared < 1.0e-12 {
                continue;
            }
            let separation = separation_squared.sqrt();
            let reference = radii[i] + radii[j];
            let argument = -CN_STEEPNESS * (separation - reference) / reference;
            let d_count_dr = -0.5 * (CN_STEEPNESS / reference) * erf_derivative(argument);
            let coefficient = d_count_dr * (weights[i] + weights[j]) / separation;
            let a = molecule.atom[i].coord;
            let b = molecule.atom[j].coord;
            for axis in 0..3 {
                let component = coefficient * (a[axis] - b[axis]);
                gradient[i][axis] += component;
                gradient[j][axis] -= component;
            }
        }
    }
    Ok(())
}

/// Cartesian gradient of a downstream quantity that depends on the EEQ
/// partial charges, given that quantity's derivative with respect to each
/// atom's own charge (`energy_gradient_wrt_charge`, i.e. `dE/dq_i`).
///
/// The charges solve `M(R) x(R) = b(R)` for `x = (q, lambda)`, so
/// `dq_i/dR_k` has an implicit part through `M` and `b`'s own geometry
/// dependence. Rather than forming the full `dq/dR` tensor, this uses the
/// discrete-adjoint trick: solving *one* extra system with the same matrix,
/// `M lambda_vec = (dE/dq, 0)`, gives `dE/dR_k = lambda_vec^T (db/dR_k -
/// dM/dR_k x)` directly, decomposed here into (1) the part transmitted
/// through each atom's coordination number (reusing the exact same
/// pairwise erf-CN structure as [`coordination_numbers`] itself, via
/// `add_raw_coordination_gradient`) and (2) the part from the Coulomb
/// block's own explicit distance dependence, accumulated pairwise below.
/// `charges` must be the EEQ solution already computed for this exact
/// geometry (from a prior [`eeq_charges`] call) -- reused here rather than
/// re-solved, since only the adjoint system, not the charges themselves,
/// is new.
pub fn eeq_charge_gradient(
    molecule: &Molecule,
    charges: &[f64],
    energy_gradient_wrt_charge: &[f64],
) -> Result<Vec<[f64; 3]>> {
    let natoms = molecule.atom.len();
    if charges.len() != natoms || energy_gradient_wrt_charge.len() != natoms {
        bail!("EEQ charge-gradient inputs must match the molecule's atom count");
    }
    if natoms == 0 {
        return Ok(Vec::new());
    }
    let params = parameters()?;
    let species = eeq_species(molecule, params)?;
    let dimension = natoms + 1;
    let matrix = build_eeq_matrix(molecule, params, &species);

    let mut g_full = Array1::<f64>::zeros(dimension);
    for i in 0..natoms {
        g_full[i] = energy_gradient_wrt_charge[i];
    }
    let lambda_vec = solve_linear_system_array2(&matrix, &g_full)
        .context("the EEQ adjoint linear system could not be solved")?;

    let mut gradient = vec![[0.0; 3]; natoms];

    // Part 2: the Coulomb block's explicit distance dependence.
    for i in 0..natoms {
        let width_i = params.charge_width[species[i]];
        for j in 0..i {
            let width_j = params.charge_width[species[j]];
            let separation_squared = squared_distance(molecule, i, j);
            if separation_squared < 1.0e-12 {
                continue;
            }
            let separation = separation_squared.sqrt();
            let gamma = 1.0 / (width_i * width_i + width_j * width_j).sqrt();
            let coulomb = erf(gamma * separation) / separation;
            let d_coulomb_dr =
                gamma * erf_derivative(gamma * separation) / separation - coulomb / separation;
            let coefficient = -(lambda_vec[i] * charges[j] + lambda_vec[j] * charges[i])
                * d_coulomb_dr
                / separation;
            let a = molecule.atom[i].coord;
            let b = molecule.atom[j].coord;
            for axis in 0..3 {
                let component = coefficient * (a[axis] - b[axis]);
                gradient[i][axis] += component;
                gradient[j][axis] -= component;
            }
        }
    }

    // Part 1: the right-hand side's coordination-number dependence.
    let raw_cn = raw_coordination_numbers(molecule)?;
    let weights = (0..natoms)
        .map(|i| {
            let db_dcn = eeq_rhs_derivative_wrt_capped_cn(
                params.cn_scaling[species[i]],
                apply_cn_ceiling(raw_cn[i]),
            );
            lambda_vec[i] * db_dcn * cn_ceiling_derivative(raw_cn[i])
        })
        .collect::<Vec<_>>();
    add_raw_coordination_gradient(molecule, &weights, &mut gradient)?;

    Ok(gradient)
}

fn squared_distance(molecule: &Molecule, i: usize, j: usize) -> f64 {
    let a = molecule.atom[i].coord;
    let b = molecule.atom[j].coord;
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[cfg(test)]
mod tests {
    use super::*;

    fn molecule_from(xyz: &str, charge: isize) -> Molecule {
        Molecule::new(xyz).charge(charge).multi(1)
    }

    #[test]
    fn charge_gradient_matches_finite_difference_of_a_synthetic_functional() {
        // A molecule with no symmetry, so every Cartesian derivative is
        // genuinely exercised (water's own C2v symmetry would leave some
        // components at exactly the same value by construction, which is a
        // weaker check).
        let molecule = molecule_from(
            "4
formaldehyde-like
O 0.00000 0.00000 0.00000
C 0.00000 0.00000 1.20000
H 0.00000 0.94000 1.76000
H 0.87000 -0.51000 1.69000
",
            0,
        );
        let natoms = molecule.atom.len();
        // Arbitrary, deliberately non-uniform weights so the test cannot
        // pass by accident (e.g. via a symmetric cancellation).
        let g = [1.3, -0.7, 2.1, -0.4];

        let base = eeq_charges(&molecule).unwrap();
        let analytic = eeq_charge_gradient(&molecule, &base.charges, &g).unwrap();

        let functional = |m: &Molecule| -> f64 {
            let result = eeq_charges(m).unwrap();
            result
                .charges
                .iter()
                .zip(g.iter())
                .map(|(q, w)| q * w)
                .sum()
        };

        let h = 2.0e-5;
        for atom in 0..natoms {
            for axis in 0..3 {
                let mut plus = molecule.clone();
                let mut minus = molecule.clone();
                plus.atom[atom].coord[axis] += h;
                minus.atom[atom].coord[axis] -= h;
                let numeric = (functional(&plus) - functional(&minus)) / (2.0 * h);
                assert!(
                    (analytic[atom][axis] - numeric).abs() < 5.0e-6,
                    "atom={atom} axis={axis} analytic={} numeric={numeric}",
                    analytic[atom][axis]
                );
            }
        }
    }

    #[test]
    fn parameters_cover_elements_up_to_radon() {
        let params = parameters().unwrap();
        assert_eq!(params.maximum_atomic_number, 86);
        // Hydrogen's published EEQ2019 values, as a spot check that the
        // extraction from xtb preserved ordering and sign.
        assert!((params.electronegativity[0] - 1.23695041).abs() < 1.0e-12);
        assert!((params.hardness[0] - (-0.35015861)).abs() < 1.0e-12);
        assert!((params.cn_scaling[0] - 0.04916110).abs() < 1.0e-12);
        assert!((params.charge_width[0] - 0.55159092).abs() < 1.0e-12);
    }

    #[test]
    fn charges_sum_to_the_molecular_charge() {
        let water = molecule_from(
            "3
water
O 0.00000 0.00000 0.11730
H 0.00000 0.75720 -0.46920
H 0.00000 -0.75720 -0.46920
",
            0,
        );
        let result = eeq_charges(&water).unwrap();
        let total: f64 = result.charges.iter().sum();
        assert!(total.abs() < 1.0e-10, "neutral water summed to {total}");

        let cation = molecule_from(
            "3
water
O 0.00000 0.00000 0.11730
H 0.00000 0.75720 -0.46920
H 0.00000 -0.75720 -0.46920
",
            1,
        );
        let charged = eeq_charges(&cation).unwrap();
        let total: f64 = charged.charges.iter().sum();
        assert!(
            (total - 1.0).abs() < 1.0e-10,
            "cationic water summed to {total}"
        );
    }

    #[test]
    fn water_oxygen_is_negative_and_hydrogens_are_equivalent() {
        let water = molecule_from(
            "3
water
O 0.00000 0.00000 0.11730
H 0.00000 0.75720 -0.46920
H 0.00000 -0.75720 -0.46920
",
            0,
        );
        let result = eeq_charges(&water).unwrap();
        assert!(
            result.charges[0] < 0.0,
            "oxygen should carry the negative charge, got {}",
            result.charges[0]
        );
        assert!(
            (result.charges[1] - result.charges[2]).abs() < 1.0e-12,
            "symmetry-equivalent hydrogens differ: {} vs {}",
            result.charges[1],
            result.charges[2]
        );
    }

    #[test]
    fn a_homonuclear_diatomic_has_vanishing_charges_by_symmetry() {
        let nitrogen = molecule_from(
            "2
N2
N 0.0 0.0 0.0
N 0.0 0.0 1.098
",
            0,
        );
        let result = eeq_charges(&nitrogen).unwrap();
        for charge in &result.charges {
            assert!(
                charge.abs() < 1.0e-12,
                "symmetric N2 should be unpolarized, got {charge}"
            );
        }
    }

    #[test]
    fn the_coordination_number_ceiling_saturates_rather_than_clipping() {
        // The cap is smooth: below the ceiling it is nearly the identity,
        // and it must never exceed the ceiling.
        let water = molecule_from(
            "3
water
O 0.00000 0.00000 0.11730
H 0.00000 0.75720 -0.46920
H 0.00000 -0.75720 -0.46920
",
            0,
        );
        let cn = coordination_numbers(&water).unwrap();
        assert!(cn[0] > 1.5 && cn[0] < 2.5, "oxygen CN was {}", cn[0]);
        for value in &cn {
            assert!(*value < CN_MAXIMUM, "CN {value} exceeded the ceiling");
        }
    }

    #[test]
    fn elements_outside_the_parameterization_are_rejected() {
        // Beyond the EEQ2019 table's radon (Z=86) limit. Built by overriding
        // a valid atom's nuclear charge rather than parsing an actual
        // superheavy element symbol, since Behemoth's atomic-mass table
        // (an unrelated, separately populated lookup used by the xyz
        // parser) does not cover every element the periodic table does.
        let mut molecule = molecule_from(
            "1
H
H 0.0 0.0 0.0
",
            0,
        );
        molecule.atom[0].nproton = 92;
        assert!(eeq_charges(&molecule).is_err());
    }
}
