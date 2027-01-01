//! Löwdin fragment operators for variational charge/spin constraints.
//! In an orthonormal AO basis a fragment is a diagonal projector P_A.
//! In the original AO basis its one-electron operator is W_A=S^(1/2) P_A
//! S^(1/2), so N_A=Tr(D W_A). This population definition is basis dependent;
//! it is not a real-space integration of a fragment's electron density.
use crate::lowdin_gendiag::lowdin_orthogonalizer;
use crate::molecule::Molecule;
use crate::numeric::linalg::{Backend, LinAlg};
use anyhow::{ensure, Result};
use ndarray::Array2;

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConstraintKind {
    Charge,
    Spin,
}

/// Library atom indices are zero-based; input-file adapters convert from one.
/// Charge is nuclear valence charge minus electrons; spin is N_alpha-N_beta.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct FragmentConstraint {
    pub atoms: Vec<usize>,
    pub kind: ConstraintKind,
    pub target: f64,
}

#[derive(Clone, Debug)]
pub(crate) struct PreparedConstraint {
    pub weights: [Array2<f64>; 2],
    /// Charge constraints internally fix electron number Z_eff-Q.
    pub target: f64,
    pub nuclear_charge: f64,
    pub specification: FragmentConstraint,
}

impl PreparedConstraint {
    /// The observable entering L=E+lambda*(observable-target). Charge uses
    /// electron population internally so a positive lambda repels electrons.
    pub fn population(&self, density: &[Array2<f64>; 2]) -> f64 {
        (0..2).map(|s| (&density[s] * &self.weights[s]).sum()).sum()
    }
    /// Convert the constrained observable back to the user's charge/spin.
    pub fn reported(&self, population: f64) -> f64 {
        match self.specification.kind {
            ConstraintKind::Charge => self.nuclear_charge - population,
            ConstraintKind::Spin => population,
        }
    }
}

/// Build atom projectors in exactly the AO order used by the SCF. Reject
/// linearly dependent constraints after removing the separately conserved
/// alpha/beta particle numbers; otherwise an arbitrary multiplier can masquerade
/// as a solution of a singular outer constraint problem.
pub(crate) fn prepare(
    m: &Molecule,
    overlap: &Array2<f64>,
    spherical: bool,
    specifications: &[FragmentConstraint],
) -> Result<Vec<PreparedConstraint>> {
    ensure!(
        !specifications.is_empty(),
        "constrained DFT requires at least one fragment constraint"
    );
    let n = overlap.nrows();
    ensure!(
        overlap.ncols() == n && n > 0,
        "invalid overlap for constraint weights"
    );
    let inverse = lowdin_orthogonalizer(overlap, 1e-12)?;
    let root = overlap.dot(&inverse);
    let owners: Vec<usize> = m
        .atom
        .iter()
        .enumerate()
        .flat_map(|(atom, a)| {
            a.basis.shells.iter().flat_map(move |shell| {
                let l = shell.lshells[0].iter().sum::<isize>() as usize;
                std::iter::repeat(atom).take(if spherical {
                    2 * l + 1
                } else {
                    shell.lshells.len()
                })
            })
        })
        .collect();
    ensure!(
        owners.len() == n,
        "fragment AO assignment differs from the SCF basis dimension"
    );
    let mut result = Vec::new();
    for spec in specifications {
        ensure!(
            spec.target.is_finite() && !spec.atoms.is_empty(),
            "constraint needs atoms and a finite target"
        );
        let mut atoms = spec.atoms.clone();
        atoms.sort_unstable();
        atoms.dedup();
        ensure!(
            atoms.len() == spec.atoms.len() && atoms.iter().all(|&a| a < m.atom.len()),
            "invalid or repeated constrained atom index"
        );
        let projector = Array2::from_diag(&ndarray::Array1::from_iter(owners.iter().map(|a| {
            if atoms.contains(a) {
                1.0
            } else {
                0.0
            }
        })));
        let weight = root.dot(&projector).dot(&root);
        let nuclear = atoms
            .iter()
            .map(|&a| m.atom[a].effective_nuclear_charge() as f64)
            .sum::<f64>();
        let (target, beta) = match spec.kind {
            ConstraintKind::Charge => (nuclear - spec.target, weight.clone()),
            ConstraintKind::Spin => (spec.target, -&weight),
        };
        result.push(PreparedConstraint {
            weights: [weight, beta],
            target,
            nuclear_charge: nuclear,
            specification: spec.clone(),
        });
    }
    let traceless: Vec<Vec<Array2<f64>>> = result
        .iter()
        .map(|constraint| {
            constraint
                .weights
                .iter()
                .map(|w| {
                    let mut a = inverse.dot(w).dot(&inverse);
                    let mean = a.diag().sum() / n as f64;
                    for i in 0..n {
                        a[(i, i)] -= mean;
                    }
                    a
                })
                .collect()
        })
        .collect();
    let gram = Array2::from_shape_fn((result.len(), result.len()), |(i, j)| {
        (0..2)
            .map(|s| (&traceless[i][s] * &traceless[j][s]).sum())
            .sum::<f64>()
    });
    let (values, _) = LinAlg::new(Backend::Auto)?.eigh(&gram)?;
    let scale = values.iter().copied().fold(0.0, f64::max);
    ensure!(scale>1e-12 && values.iter().all(|&v|v>1e-10*scale),
        "fragment constraints are redundant with each other or fixed total spin populations; omit a dependent constraint");
    Ok(result)
}
