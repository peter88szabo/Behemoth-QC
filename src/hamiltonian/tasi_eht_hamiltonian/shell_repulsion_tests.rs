//! TASI1 shell-resolved repulsion: reduction to TASI, and gradient checks.


use anyhow::Result;

use crate::molecule::Molecule;

use super::shell_repulsion::{
    shell_resolved_repulsion_energy, shell_resolved_repulsion_gradient, shell_weights,
};
use super::*;

fn methanol() -> Molecule {
    let xyz = "6
methanol
C  -0.047131  0.664389  0.000000
O  -0.047131 -0.758551  0.000000
H  -1.092995  0.969785  0.000000
H   0.878534 -1.048458  0.000000
H   0.437145  1.080376  0.891772
H   0.437145  1.080376 -0.891772
";
    Molecule::new(xyz).charge(0).multi(1).basis("sto-3g")
}

/// Shell weights must reproduce the free-atom configuration and sum to `Z`.
///
/// The sum rule is what makes TASI1 collapse onto TASI, so it is asserted
/// directly rather than left implicit.
#[test]
fn shell_weights_sum_to_the_nuclear_charge() -> Result<()> {
    let mol = methanol();
    let params = TasiEhtParams::from_default_json_file()?;
    for (index, atom) in mol.atom.iter().enumerate() {
        let shells = shell_weights(&mol, &params, index)?;
        let total: f64 = shells.iter().map(|shell| shell.weight).sum();
        assert!(
            (total - atom.nproton as f64).abs() < 1.0e-12,
            "atom {index} ({}) weights sum to {total}, expected Z = {}",
            atom.element,
            atom.nproton
        );
    }
    // Carbon: 1s2 2s2 2p2.
    let carbon = shell_weights(&mol, &params, 0)?;
    let weights: Vec<f64> = carbon.iter().map(|shell| shell.weight).collect();
    assert_eq!(weights, vec![2.0, 2.0, 2.0], "carbon aufbau filling");
    // Oxygen: 1s2 2s2 2p4.
    let oxygen = shell_weights(&mol, &params, 1)?;
    let weights: Vec<f64> = oxygen.iter().map(|shell| shell.weight).collect();
    assert_eq!(weights, vec![2.0, 2.0, 4.0], "oxygen aufbau filling");
    Ok(())
}

/// With degenerate shell parameters, TASI1 must reproduce TASI **exactly**.
///
/// This is the defining property of the generalisation: when every shell of
/// an atom carries the atom's `delta` and `phi`, the exponential factors out
/// of the double sum and `sum_i w_i sum_j w_j = Z_A Z_B` restores Eq. (12).
/// The parameter file has no per-shell `delta`/`phi` yet, so this is the
/// state a refit starts from — and an exact agreement, not a tolerance.
#[test]
fn degenerate_shell_parameters_reproduce_the_atom_resolved_repulsion() -> Result<()> {
    let mol = methanol();
    let mut params = TasiEhtParams::from_default_json_file()?;

    params.repulsion_kind = TasiRepulsionKind::AtomResolved;
    let atom_resolved = repulsion_energy(&mol, &params)?;
    params.repulsion_kind = TasiRepulsionKind::ShellResolved;
    let shell_resolved = shell_resolved_repulsion_energy(&mol, &params)?;

    let error = (shell_resolved - atom_resolved).abs() / atom_resolved.abs();
    println!(
        "E_rep atom-resolved {atom_resolved:.15e}  shell-resolved {shell_resolved:.15e}  \
         rel {error:.2e}"
    );
    assert!(
        error < 1.0e-13,
        "TASI1 must reduce to TASI for degenerate shell parameters: \
         {shell_resolved:.15e} vs {atom_resolved:.15e}"
    );
    Ok(())
}

/// The shell-resolved repulsion gradient against finite differences.
///
/// Uses genuinely distinct per-shell parameters, so this exercises the
/// shell-pair sum rather than the degenerate case.
#[test]
fn shell_resolved_repulsion_gradient_matches_finite_differences() -> Result<()> {
    let mol = methanol();
    let mut params = TasiEhtParams::from_default_json_file()?;
    params.repulsion_kind = TasiRepulsionKind::ShellResolved;

    // Give each shell its own repulsion so the double sum cannot collapse.
    for (index, atom) in params.atoms.iter_mut() {
        let base_delta = atom.delta;
        let base_phi = atom.phi;
        for (order, shell) in atom.shells.values_mut().enumerate() {
            let scale = 1.0 + 0.15 * order as f64;
            shell.delta = Some(base_delta * scale);
            shell.phi = Some(base_phi * (1.0 + 0.05 * order as f64));
        }
        let _ = index;
    }

    let analytic = shell_resolved_repulsion_gradient(&mol, &params)?;
    let step = 1.0e-6;
    let mut worst = 0.0_f64;
    for atom_index in 0..mol.atom.len() {
        for axis in 0..3 {
            let mut up = mol.clone();
            up.atom[atom_index].coord[axis] += step;
            let mut down = mol.clone();
            down.atom[atom_index].coord[axis] -= step;
            let numerical = (shell_resolved_repulsion_energy(&up, &params)?
                - shell_resolved_repulsion_energy(&down, &params)?)
                / (2.0 * step);
            worst = worst.max((analytic[3 * atom_index + axis] - numerical).abs());
        }
    }
    println!("worst |dE_rep analytic - finite difference| = {worst:.3e}");
    assert!(
        worst < 1.0e-7,
        "shell-resolved repulsion gradient disagrees with finite differences by {worst:.3e}"
    );
    Ok(())
}
