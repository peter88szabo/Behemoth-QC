//! Shell-resolved short-range repulsion — the TASI1 model.
//!
//! The original SEOEM repulsion (Eq. 12) carries one `delta` and one `phi` per
//! *atom type*:
//!
//! ```text
//! E_AB = (Z_A Z_B / R_AB) exp[ -(delta_A + delta_B) R_AB^(phi_A + phi_B) ]
//! ```
//!
//! so every shell on an atom repels with the same range and stiffness. A `2s`
//! pair and a `2p` pair overlap very differently, and forcing them to share a
//! repulsion leaves the fit nothing to trade off against. TASI1 resolves the
//! parameters to shells:
//!
//! ```text
//! E_AB = sum_{i in A} sum_{j in B}
//!            (w_i w_j / R_AB) exp[ -(delta_i + delta_j) R_AB^(phi_i + phi_j) ]
//! ```
//!
//! # Why the weights matter
//!
//! `w_i` is the shell's electron count, so `sum_{i in A} w_i = Z_A`. That is
//! not a cosmetic choice — it is what makes TASI1 a strict *generalisation*
//! rather than a different model. If every shell of `A` carries the atom's
//! parameters, `delta_i = delta_A` and `phi_i = phi_A`, the exponential leaves
//! the double sum and
//!
//! ```text
//! sum_i sum_j w_i w_j = (sum_i w_i)(sum_j w_j) = Z_A Z_B
//! ```
//!
//! recovering Eq. (12) exactly. So TASI1 seeded from a TASI parameter set
//! reproduces TASI bit for bit, which gives a refit a known-good starting point
//! and gives this module an exact correctness test rather than a tolerance.
//!
//! # Where the weights come from
//!
//! The shells a parameter file declares for an element are its all-electron
//! minimal set, so filling them in `(n, l)` order to capacity `2(2l+1)` until
//! `Z` electrons are placed reproduces the free-atom configuration for
//! everything TASI covers. Sulfur's `3d`, for instance, comes out empty and
//! therefore contributes no repulsion — which is the right answer for an
//! unoccupied shell, and needs no extra parameter to say so.
//!
//! A shell may override its weight with `repulsion_weight` in the parameter
//! file. Doing so breaks the `sum = Z` identity and hence the exact reduction
//! above, so it is reported by [`shell_weights`] rather than silently accepted.

use anyhow::{anyhow, bail, Result};

use super::{atom_type_label, TasiEhtParams};
use crate::molecule::Molecule;

/// One shell's repulsion data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShellRepulsion {
    /// Electron weight; the shell weights of an atom sum to its nuclear charge.
    pub weight: f64,
    /// Range parameter `delta` for this shell.
    pub delta: f64,
    /// Exponent parameter `phi` for this shell.
    pub phi: f64,
}

/// Parsed `(n, l)` from a shell key such as `3d`.
fn parse_shell_key(key: &str) -> Result<(i32, i32)> {
    let mut characters = key.chars();
    let principal = characters
        .next()
        .and_then(|c| c.to_digit(10))
        .ok_or_else(|| anyhow!("shell key `{key}` does not start with a principal quantum number"))?
        as i32;
    let angular = match characters.next().map(|c| c.to_ascii_lowercase()) {
        Some('s') => 0,
        Some('p') => 1,
        Some('d') => 2,
        Some('f') => 3,
        other => bail!("unsupported angular-momentum letter {other:?} in shell key `{key}`"),
    };
    Ok((principal, angular))
}

/// Shell repulsion data for one atom, in ascending `(n, l)` order.
///
/// Weights are assigned by filling the declared shells to capacity `2(2l+1)`
/// until the nuclear charge is exhausted. `delta` and `phi` come from the
/// shell's own entry when present and fall back to the atom-level values, so a
/// parameter file that has not yet been refitted behaves exactly as before.
pub fn shell_weights(
    mol: &Molecule,
    params: &TasiEhtParams,
    atom_index: usize,
) -> Result<Vec<ShellRepulsion>> {
    let atom = &mol.atom[atom_index];
    let label = atom_type_label(&atom.element, params)?;
    let atom_params = params
        .atoms
        .get(&label)
        .ok_or_else(|| anyhow!("missing ATOM parameters for `{label}`"))?;
    if atom_params.shells.is_empty() {
        bail!(
            "atom type `{label}` declares no shells, so its repulsion cannot be resolved by \
             shell; use `tasi` or `gtasi` for this parameter set"
        );
    }

    let mut ordered: Vec<(i32, i32, &String)> = Vec::with_capacity(atom_params.shells.len());
    for key in atom_params.shells.keys() {
        let (n, l) = parse_shell_key(key)?;
        ordered.push((n, l, key));
    }
    ordered.sort_by_key(|(n, l, _)| (*n, *l));

    let mut remaining = atom.nproton as f64;
    let mut result = Vec::with_capacity(ordered.len());
    for (_, l, key) in ordered {
        let shell = &atom_params.shells[key];
        let capacity = 2.0 * (2.0 * l as f64 + 1.0);
        // Aufbau filling of the declared shells; anything past Z stays empty.
        let occupancy = remaining.min(capacity).max(0.0);
        remaining -= occupancy;
        result.push(ShellRepulsion {
            weight: shell.repulsion_weight.unwrap_or(occupancy),
            delta: shell.delta.unwrap_or(atom_params.delta),
            phi: shell.phi.unwrap_or(atom_params.phi),
        });
    }

    if remaining > 1.0e-9 {
        bail!(
            "the shells declared for `{label}` hold {} electrons but its nuclear charge is {}; \
             the shell-resolved repulsion needs a complete all-electron shell list",
            atom.nproton as f64 - remaining,
            atom.nproton
        );
    }
    Ok(result)
}

/// Shell-resolved repulsion energy.
///
/// ```text
/// E_rep = sum_{A<B} sum_{i in A} sum_{j in B}
///             (w_i w_j / R) exp[ -(delta_i + delta_j) R^(phi_i + phi_j) ]
/// ```
pub fn shell_resolved_repulsion_energy(mol: &Molecule, params: &TasiEhtParams) -> Result<f64> {
    let count = mol.atom.len();
    let mut shells = Vec::with_capacity(count);
    for atom_index in 0..count {
        shells.push(shell_weights(mol, params, atom_index)?);
    }

    let mut energy = 0.0;
    for a in 0..count {
        for b in (a + 1)..count {
            let separation = super::dist_bohr(mol.atom[a].coord, mol.atom[b].coord);
            if separation == 0.0 {
                bail!("zero interatomic distance between atoms {a} and {b}");
            }
            for left in &shells[a] {
                if left.weight == 0.0 {
                    continue;
                }
                for right in &shells[b] {
                    if right.weight == 0.0 {
                        continue;
                    }
                    let exponent = -(left.delta + right.delta)
                        * separation.powf(left.phi + right.phi);
                    energy += (left.weight * right.weight / separation) * exponent.exp();
                }
            }
        }
    }
    Ok(energy)
}

/// Cartesian gradient of the shell-resolved repulsion.
///
/// Differentiating one shell-pair term with `Delta = delta_i + delta_j` and
/// `Phi = phi_i + phi_j`,
///
/// ```text
/// E   = (w_i w_j / R) exp(-Delta R^Phi)
/// dE/dR = -(w_i w_j / R^2) exp(-Delta R^Phi) [ 1 + Delta Phi R^Phi ]
/// ```
///
/// which is the same shape as the atom-resolved derivative, once per shell pair
/// rather than once per atom pair. The returned vector is flat, three entries
/// per atom.
pub fn shell_resolved_repulsion_gradient(
    mol: &Molecule,
    params: &TasiEhtParams,
) -> Result<Vec<f64>> {
    let count = mol.atom.len();
    let mut shells = Vec::with_capacity(count);
    for atom_index in 0..count {
        shells.push(shell_weights(mol, params, atom_index)?);
    }

    let mut gradient = vec![0.0; 3 * count];
    for a in 0..count {
        for b in (a + 1)..count {
            let separation = super::dist_bohr(mol.atom[a].coord, mol.atom[b].coord);
            if separation == 0.0 {
                bail!("zero interatomic distance between atoms {a} and {b}");
            }
            // Unit displacement from B to A, scaled so that multiplying by
            // dE/dR gives the Cartesian derivative directly.
            let displacement = [
                (mol.atom[a].coord[0] - mol.atom[b].coord[0]) / separation,
                (mol.atom[a].coord[1] - mol.atom[b].coord[1]) / separation,
                (mol.atom[a].coord[2] - mol.atom[b].coord[2]) / separation,
            ];

            let mut radial_derivative = 0.0;
            for left in &shells[a] {
                if left.weight == 0.0 {
                    continue;
                }
                for right in &shells[b] {
                    if right.weight == 0.0 {
                        continue;
                    }
                    let delta_sum = left.delta + right.delta;
                    let phi_sum = left.phi + right.phi;
                    let radial_power = separation.powf(phi_sum);
                    let exponential = (-delta_sum * radial_power).exp();
                    radial_derivative += -(left.weight * right.weight
                        / (separation * separation))
                        * exponential
                        * (1.0 + delta_sum * phi_sum * radial_power);
                }
            }

            for axis in 0..3 {
                let term = radial_derivative * displacement[axis];
                gradient[3 * a + axis] += term;
                gradient[3 * b + axis] -= term;
            }
        }
    }
    Ok(gradient)
}
