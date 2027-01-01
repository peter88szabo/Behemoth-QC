//! Transition dipoles and oscillator strengths between CASSCF states.
//!
//! All states of one state-averaged calculation share one set of orbitals and
//! their CI vectors are orthogonal, so the transition density has no inactive
//! part and the transition dipole is an active-space contraction:
//!
//! ```text
//! gamma^{0n}_pq = <0| E_pq |n>                       spin-summed, active p, q
//! D_{0n}        = - sum_pq gamma^{0n}_pq <p| r |q>   electrons carry charge -1
//! f_{0n}        = (2/3) (E_n - E_0) |D_{0n}|^2       atomic units
//! ```
//!
//! Transitions are reported within each multiplicity block, from its lowest
//! state; between blocks the spin-free dipole vanishes identically (that
//! intensity is zero in this spin-free model). The overall sign of `D` is the
//! arbitrary relative phase of the two CI vectors; `|D|^2` and `f` are not.
//! Compared with ORCA's "ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE
//! MOMENTS" table.

use anyhow::{ensure, Result};
use ndarray::Array2;

use super::rdm::accumulate_transition;
use super::result::CasscfResult;
use super::strings::ExcitationTable;
use crate::correlation::xtb_correlation_methods::casci::Determinant;

/// One absorption line.
#[derive(Debug, Clone)]
pub struct Transition {
    /// Indices into [`CasscfResult::state_energies`].
    pub from: usize,
    pub to: usize,
    /// Multiplicity of both states, when spin blocks were used.
    pub multiplicity: Option<usize>,
    /// `E_to - E_from`, Eh.
    pub excitation_energy: f64,
    /// Transition dipole, atomic units.
    pub dipole: [f64; 3],
    pub oscillator_strength: f64,
}

/// `gamma^{bra,ket}_pq = <bra| E_pq |ket>`, spin-summed, over the active space.
pub fn transition_one_particle(
    bra: &[f64],
    ket: &[f64],
    determinants: &[Determinant],
    n_orbitals: usize,
) -> Result<Array2<f64>> {
    let first = determinants.first().ok_or_else(|| anyhow::anyhow!("no determinants"))?;
    let alpha = ExcitationTable::build(n_orbitals, first.alpha_bits.count_ones() as usize)?;
    let beta = ExcitationTable::build(n_orbitals, first.beta_bits.count_ones() as usize)?;
    ensure!(
        bra.len() == ket.len() && bra.len() == alpha.len() * beta.len(),
        "CI vectors do not match the determinant space"
    );
    let mut out = Array2::<f64>::zeros((n_orbitals, n_orbitals));
    accumulate_transition(bra, ket, &alpha, &beta, 1.0, &mut out);
    Ok(out)
}

/// Active-orbital matrices `<p| r_k |q>` from AO dipole integrals.
fn active_dipole_matrices(result: &CasscfResult, ao_dipoles: &[Array2<f64>; 3]) -> [Array2<f64>; 3] {
    let n_ao = result.molecular_orbitals.nrows();
    let active = &result.active_orbitals;
    let mut c_active = Array2::<f64>::zeros((n_ao, active.len()));
    for (local, &orbital) in active.iter().enumerate() {
        c_active.column_mut(local).assign(&result.molecular_orbitals.column(orbital));
    }
    [0, 1, 2].map(|k| c_active.t().dot(&ao_dipoles[k]).dot(&c_active))
}

fn line(
    from: usize,
    to: usize,
    multiplicity: Option<usize>,
    energies: (f64, f64),
    density: &Array2<f64>,
    dipole_matrices: &[Array2<f64>; 3],
) -> Transition {
    let dipole = [0, 1, 2].map(|k| -(density * &dipole_matrices[k]).sum());
    let excitation_energy = energies.1 - energies.0;
    let squared: f64 = dipole.iter().map(|d| d * d).sum();
    Transition {
        from,
        to,
        multiplicity,
        excitation_energy,
        dipole,
        oscillator_strength: 2.0 / 3.0 * excitation_energy * squared,
    }
}

/// Transitions from the lowest state of each multiplicity block to the others.
pub fn absorption_spectrum(result: &CasscfResult, ao_dipoles: &[Array2<f64>; 3]) -> Result<Vec<Transition>> {
    let dipole_matrices = active_dipole_matrices(result, ao_dipoles);
    let n_active = result.active_orbitals.len();
    let mut lines = Vec::new();
    if result.ci_blocks.is_empty() {
        let n_states = result.state_energies.len();
        ensure!(result.ci_vectors.ncols() >= n_states, "fewer CI vectors than states");
        let ground = result.ci_vectors.column(0).to_vec();
        for n in 1..n_states {
            let excited = result.ci_vectors.column(n).to_vec();
            let density = transition_one_particle(&ground, &excited, &result.determinants, n_active)?;
            lines.push(line(
                0,
                n,
                None,
                (result.state_energies[0], result.state_energies[n]),
                &density,
                &dipole_matrices,
            ));
        }
    } else {
        let mut offset = 0;
        for block in &result.ci_blocks {
            let n_states = block.energies.len();
            let ground = block.vectors.column(0).to_vec();
            for n in 1..n_states {
                let excited = block.vectors.column(n).to_vec();
                let density = transition_one_particle(&ground, &excited, &block.determinants, n_active)?;
                lines.push(line(
                    offset,
                    offset + n,
                    Some(block.multiplicity),
                    (block.energies[0], block.energies[n]),
                    &density,
                    &dipole_matrices,
                ));
            }
            offset += n_states;
        }
    }
    Ok(lines)
}
