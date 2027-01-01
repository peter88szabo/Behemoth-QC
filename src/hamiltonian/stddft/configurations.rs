use anyhow::{bail, ensure, Result};

use super::charges::{ContractedCharges, LowdinChargeWorkspace};
use super::types::{
    StddftConfiguration, StddftConfigurationOrigin, StddftInput, StddftOptions, EV_TO_HARTREE,
};

#[derive(Debug)]
pub(crate) struct ActiveOrbitals {
    pub(crate) occupied: Vec<usize>,
    pub(crate) virtuals: Vec<usize>,
}

#[derive(Debug, Clone)]
pub(crate) struct SelectedEntry {
    pub(crate) occupied_local: usize,
    pub(crate) virtual_local: usize,
    pub(crate) configuration: StddftConfiguration,
}

#[derive(Debug)]
pub(crate) struct SelectedConfigurations {
    pub(crate) entries: Vec<SelectedEntry>,
    pub(crate) n_primary: usize,
    pub(crate) n_perturbative: usize,
    pub(crate) average_pt2_lowering: f64,
    pub(crate) maximum_pt2_lowering: f64,
}

pub(crate) fn select_active_orbitals(
    input: &StddftInput<'_>,
    options: &StddftOptions,
) -> Result<ActiveOrbitals> {
    validate_input(input, options)?;
    let mut occupied = Vec::new();
    let mut virtuals = Vec::new();
    let mut fractional = Vec::new();
    for (orbital, &occupation) in input.occupations.iter().enumerate() {
        if occupation > 2.0 - options.occ_threshold {
            occupied.push(orbital);
        } else if occupation < options.virtual_threshold {
            virtuals.push(orbital);
        } else {
            fractional.push((orbital, occupation));
        }
    }
    if !fractional.is_empty() {
        bail!(
            "closed-shell sTDA does not accept singly or fractionally occupied orbitals; first offending orbital {} has occupation {}",
            fractional[0].0 + 1,
            fractional[0].1
        );
    }
    ensure!(
        !occupied.is_empty(),
        "sTDA needs at least one doubly occupied orbital"
    );
    ensure!(
        !virtuals.is_empty(),
        "sTDA needs at least one virtual orbital"
    );

    occupied.sort_by(|&left, &right| input.mo_energies[left].total_cmp(&input.mo_energies[right]));
    virtuals.sort_by(|&left, &right| input.mo_energies[left].total_cmp(&input.mo_energies[right]));
    let homo = occupied
        .iter()
        .map(|&orbital| input.mo_energies[orbital])
        .fold(f64::NEG_INFINITY, f64::max);
    let lumo = virtuals
        .iter()
        .map(|&orbital| input.mo_energies[orbital])
        .fold(f64::INFINITY, f64::min);
    let emax = options.spectral_range_ev * EV_TO_HARTREE;
    // Grimme's safe orbital window: deps = 2 (1 + 0.8 ax) Emax.
    let orbital_window = 2.0 * (1.0 + 0.8 * options.exact_exchange) * emax;
    let occupied_cutoff = lumo - orbital_window;
    let virtual_cutoff = homo + orbital_window;
    occupied.retain(|&orbital| input.mo_energies[orbital] > occupied_cutoff);
    virtuals.retain(|&orbital| input.mo_energies[orbital] < virtual_cutoff);
    ensure!(
        !occupied.is_empty(),
        "sTDA automatic occupied active space is empty"
    );
    ensure!(
        !virtuals.is_empty(),
        "sTDA automatic virtual active space is empty"
    );
    Ok(ActiveOrbitals { occupied, virtuals })
}

pub(crate) fn select_configurations(
    input: &StddftInput<'_>,
    options: &StddftOptions,
    charges: &LowdinChargeWorkspace,
    contracted: &ContractedCharges,
) -> Result<SelectedConfigurations> {
    let emax = options.spectral_range_ev * EV_TO_HARTREE;
    let secondary_ceiling = options
        .secondary_energy_ceiling_ev
        .map(|energy| energy * EV_TO_HARTREE)
        .unwrap_or(f64::INFINITY);
    let spin_factor = options.spin_channel.direct_factor();
    let mut primary = Vec::<SelectedEntry>::new();
    let mut secondary = Vec::<SelectedEntry>::new();

    for occupied_local in 0..charges.nocc() {
        let occupied = charges.occupied[occupied_local];
        for virtual_local in 0..charges.nvirt() {
            let virtual_orbital = charges.virtuals[virtual_local];
            let energy_gap = input.mo_energies[virtual_orbital] - input.mo_energies[occupied];
            if energy_gap <= 0.0 {
                continue;
            }
            let direct = contracted.transition_term(
                charges,
                occupied_local,
                virtual_local,
                occupied_local,
                virtual_local,
            );
            let exchange = contracted.exchange_term(
                charges,
                occupied_local,
                virtual_local,
                occupied_local,
                virtual_local,
            );
            let mut diagonal_energy = energy_gap - exchange + spin_factor * direct;
            if options.apply_local_correction {
                diagonal_energy += local_correction(direct, options);
            }
            let entry = SelectedEntry {
                occupied_local,
                virtual_local,
                configuration: StddftConfiguration {
                    occupied,
                    virtual_orbital,
                    energy_gap,
                    diagonal_energy,
                    origin: StddftConfigurationOrigin::EnergyWindow,
                },
            };
            if diagonal_energy <= emax {
                primary.push(entry);
            } else if diagonal_energy < secondary_ceiling {
                secondary.push(entry);
            }
        }
    }

    ensure!(
        !primary.is_empty(),
        "sTDA primary configuration space is empty; increase spectral_range_ev"
    );
    primary.sort_by(|left, right| {
        left.configuration
            .diagonal_energy
            .total_cmp(&right.configuration.diagonal_energy)
    });

    let n_primary = primary.len();
    let mut pt2_lowering = vec![0.0_f64; n_primary];
    let mut included_secondary = Vec::new();
    for mut candidate in secondary {
        let mut contributions = vec![0.0_f64; n_primary];
        for (index, reference) in primary.iter().enumerate() {
            let coupling =
                configuration_coupling(spin_factor, charges, contracted, &candidate, reference);
            let denominator = candidate.configuration.diagonal_energy
                - reference.configuration.diagonal_energy
                + 1.0e-10;
            contributions[index] = coupling * coupling / denominator;
        }
        let total = contributions.iter().sum::<f64>();
        if total > options.perturbative_threshold {
            candidate.configuration.origin = StddftConfigurationOrigin::PerturbativeSelection;
            included_secondary.push(candidate);
        } else {
            for (target, contribution) in pt2_lowering.iter_mut().zip(contributions) {
                *target += contribution;
            }
        }
    }

    for (entry, &lowering) in primary.iter_mut().zip(&pt2_lowering) {
        entry.configuration.diagonal_energy -= lowering;
    }
    let average_pt2_lowering = pt2_lowering.iter().sum::<f64>() / n_primary as f64;
    let maximum_pt2_lowering = pt2_lowering.iter().copied().fold(0.0_f64, f64::max);
    let n_perturbative = included_secondary.len();
    primary.extend(included_secondary);

    Ok(SelectedConfigurations {
        entries: primary,
        n_primary,
        n_perturbative,
        average_pt2_lowering,
        maximum_pt2_lowering,
    })
}

pub(crate) fn configuration_coupling(
    spin_factor: f64,
    charges: &LowdinChargeWorkspace,
    contracted: &ContractedCharges,
    left: &SelectedEntry,
    right: &SelectedEntry,
) -> f64 {
    let direct = contracted.transition_term(
        charges,
        left.occupied_local,
        left.virtual_local,
        right.occupied_local,
        right.virtual_local,
    );
    let exchange = contracted.exchange_term(
        charges,
        left.occupied_local,
        left.virtual_local,
        right.occupied_local,
        right.virtual_local,
    );
    spin_factor * direct - exchange
}

fn local_correction(exchange_like_self: f64, options: &StddftOptions) -> f64 {
    let maximum = options.local_correction_max_ev * EV_TO_HARTREE;
    let sigma = options.local_correction_sigma_ev * EV_TO_HARTREE;
    maximum / (1.0 + (exchange_like_self / sigma).powi(4))
}

fn validate_input(input: &StddftInput<'_>, options: &StddftOptions) -> Result<()> {
    let (nbf, norb) = input.coefficients.dim();
    ensure!(
        input.overlap.dim() == (nbf, nbf),
        "sTDA overlap and coefficient dimensions differ"
    );
    ensure!(
        input.occupations.len() == norb && input.mo_energies.len() == norb,
        "sTDA occupations and orbital energies must match coefficient columns"
    );
    ensure!(
        input.ao_to_atom.len() >= nbf,
        "sTDA ao_to_atom mapping is too short"
    );
    ensure!(
        !input.atom_labels.is_empty(),
        "sTDA requires at least one atom"
    );
    ensure!(
        options.occ_threshold >= 0.0 && options.virtual_threshold >= 0.0,
        "sTDA occupation thresholds must be non-negative"
    );
    if let Some(dipoles) = input.dipole_matrices {
        for (component, matrix) in dipoles.iter().enumerate() {
            ensure!(
                matrix.dim() == (nbf, nbf),
                "sTDA AO dipole component {component} has the wrong dimension"
            );
        }
    }
    Ok(())
}
