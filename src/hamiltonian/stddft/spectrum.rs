use anyhow::{ensure, Result};
use ndarray::Array2;

use super::charges::LowdinChargeWorkspace;
use super::configurations::SelectedConfigurations;
use super::types::{StddftInput, StddftSpinChannel};

pub(crate) struct TransitionProperties {
    pub(crate) dipoles: Option<Vec<[f64; 3]>>,
    pub(crate) oscillator_strengths: Option<Vec<f64>>,
}

pub(crate) fn transition_properties(
    input: &StddftInput<'_>,
    spin_channel: StddftSpinChannel,
    charges: &LowdinChargeWorkspace,
    selected: &SelectedConfigurations,
    excitation_energies: &[f64],
    eigenvectors: &Array2<f64>,
) -> Result<TransitionProperties> {
    ensure!(
        eigenvectors.nrows() == selected.entries.len()
            && eigenvectors.ncols() == excitation_energies.len(),
        "sTDA eigenvectors do not match configuration and root counts"
    );
    if spin_channel == StddftSpinChannel::Triplet {
        let dipoles = vec![[0.0; 3]; excitation_energies.len()];
        let oscillator_strengths = vec![0.0; excitation_energies.len()];
        return Ok(TransitionProperties {
            dipoles: Some(dipoles),
            oscillator_strengths: Some(oscillator_strengths),
        });
    }
    let Some(ao_dipoles) = input.dipole_matrices else {
        return Ok(TransitionProperties {
            dipoles: None,
            oscillator_strengths: None,
        });
    };

    let nbf = input.coefficients.nrows();
    let mut occupied_coefficients = Array2::<f64>::zeros((nbf, charges.nocc()));
    let mut virtual_coefficients = Array2::<f64>::zeros((nbf, charges.nvirt()));
    for (local, &global) in charges.occupied.iter().enumerate() {
        occupied_coefficients
            .column_mut(local)
            .assign(&input.coefficients.column(global));
    }
    for (local, &global) in charges.virtuals.iter().enumerate() {
        virtual_coefficients
            .column_mut(local)
            .assign(&input.coefficients.column(global));
    }

    let mo_dipoles = ao_dipoles.map(|operator| {
        occupied_coefficients
            .t()
            .dot(&operator.dot(&virtual_coefficients))
    });
    let mut root_dipoles = Vec::with_capacity(excitation_energies.len());
    let mut oscillator_strengths = Vec::with_capacity(excitation_energies.len());
    for (root, &energy) in excitation_energies.iter().enumerate() {
        let mut dipole = [0.0_f64; 3];
        for (configuration, entry) in selected.entries.iter().enumerate() {
            let amplitude = eigenvectors[(configuration, root)];
            for component in 0..3 {
                dipole[component] += std::f64::consts::SQRT_2
                    * amplitude
                    * mo_dipoles[component][(entry.occupied_local, entry.virtual_local)];
            }
        }
        let norm_squared = dipole.iter().map(|value| value * value).sum::<f64>();
        root_dipoles.push(dipole);
        oscillator_strengths.push((2.0 / 3.0) * energy.max(0.0) * norm_squared);
    }
    Ok(TransitionProperties {
        dipoles: Some(root_dipoles),
        oscillator_strengths: Some(oscillator_strengths),
    })
}
