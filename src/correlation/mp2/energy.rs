use anyhow::{bail, Result};
use ndarray::Array4;

/// Internal spin-resolved MP2 energy components before the public result is built.
pub(crate) struct Mp2EnergyComponents {
    pub opposite_spin: f64,
    pub same_spin: f64,
    pub smallest_denominator: f64,
    pub excitation_terms: usize,
}

/// Evaluates the canonical restricted closed-shell MP2 energy expression.
///
/// For every correlated occupied pair i,j and virtual pair a,b, the spatial-MO
/// contribution is
///
/// (i a | j b) times [2 (i a | j b) - (i b | j a)]
/// divided by epsilon_i + epsilon_j - epsilon_a - epsilon_b.
///
/// The same expression is accumulated as separate opposite-spin and same-spin
/// contributions. Their sum is the ordinary unscaled closed-shell MP2 energy.
pub(crate) fn evaluate_closed_shell_mp2(
    occupied_virtual_eris: &Array4<f64>,
    orbital_energies: &[f64],
    occupied_orbitals: usize,
    frozen_occupied_orbitals: usize,
    denominator_tolerance: f64,
) -> Result<Mp2EnergyComponents> {
    let correlated_occupied = occupied_orbitals - frozen_occupied_orbitals;
    let virtual_orbitals = orbital_energies.len() - occupied_orbitals;
    if occupied_virtual_eris.dim()
        != (
            correlated_occupied,
            virtual_orbitals,
            correlated_occupied,
            virtual_orbitals,
        )
    {
        bail!("MP2 occupied-virtual ERI block has an unexpected dimension");
    }

    let mut opposite_spin = 0.0;
    let mut same_spin = 0.0;
    let mut smallest_denominator = f64::INFINITY;
    let mut excitation_terms = 0usize;

    for i_local in 0..correlated_occupied {
        let i_mo = frozen_occupied_orbitals + i_local;
        for j_local in 0..correlated_occupied {
            let j_mo = frozen_occupied_orbitals + j_local;
            for a_local in 0..virtual_orbitals {
                let a_mo = occupied_orbitals + a_local;
                for b_local in 0..virtual_orbitals {
                    let b_mo = occupied_orbitals + b_local;
                    let denominator = orbital_energies[i_mo] + orbital_energies[j_mo]
                        - orbital_energies[a_mo]
                        - orbital_energies[b_mo];
                    let denominator_magnitude = denominator.abs();
                    if denominator_magnitude < denominator_tolerance {
                        bail!(
                            "MP2 denominator below tolerance for orbitals i={}, j={}, a={}, b={}: {:.6e} Hartree",
                            i_mo + 1,
                            j_mo + 1,
                            a_mo + 1,
                            b_mo + 1,
                            denominator
                        );
                    }
                    smallest_denominator = smallest_denominator.min(denominator_magnitude);

                    let coulomb = occupied_virtual_eris[(i_local, a_local, j_local, b_local)];
                    let exchange = occupied_virtual_eris[(i_local, b_local, j_local, a_local)];

                    // Opposite-spin pairs contain no exchange subtraction.
                    opposite_spin += coulomb * coulomb / denominator;

                    // Same-spin pairs contain the antisymmetrized spatial integral.
                    same_spin += coulomb * (coulomb - exchange) / denominator;
                    excitation_terms += 1;
                }
            }
        }
    }

    Ok(Mp2EnergyComponents {
        opposite_spin,
        same_spin,
        smallest_denominator,
        excitation_terms,
    })
}
