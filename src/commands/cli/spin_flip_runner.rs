//! Running and reporting spin-flip TDA from the command line.
//!
//! Spin flip is a different *method* rather than a setting on an ordinary
//! response calculation, and its output reflects that: the roots are measured
//! from the high-spin reference and the lowest of them is normally the ground
//! state, so a table of "excitation energies" would be meaningless without
//! saying what they are measured from. This prints both scales, and prints
//! `<S^2>` beside every state because the `M_S = 0` determinants a single flip
//! reaches are spin mixtures whose character has to be read rather than
//! assumed.

use anyhow::Result;
use behemoth::hamiltonian::hartree_fock::UhfResult;
use behemoth::hamiltonian::tddft::spin_flip::{
    spin_flip_absorption, spin_flip_tda_from_unrestricted, SpinFlipOptions,
};
use behemoth::molecule::Molecule;

use super::Cli;

/// Runs spin-flip TDA on a converged high-spin reference and prints the
/// states, their spin, and the absorption spectrum out of the lowest one.
pub(crate) fn run(molecule: &mut Molecule, cli: &Cli, reference: &UhfResult) -> Result<()> {
    let roots = cli
        .exact_response
        .resolved_options(cli)
        .number_of_roots
        .unwrap_or(6);
    let states = spin_flip_tda_from_unrestricted(
        molecule,
        reference,
        // Hartree-Fock: the matrix is exact SF-CIS.
        1.0,
        SpinFlipOptions {
            roots: Some(roots),
            max_memory_mb: cli.max_memory_mb.unwrap_or(1024),
        },
    )?;

    println!();
    println!("Spin-flip TDA (SF-CIS) from the high-spin reference");
    println!(
        "  Reference: {} alpha and {} beta electrons, M_S = {:.1} -> targets at M_S = {:.1}",
        reference.alpha_electrons,
        reference.beta_electrons,
        0.5 * (reference.alpha_electrons as f64 - reference.beta_electrons as f64),
        states.magnetic_quantum_number
    );
    println!("  Reference energy: {:.9} Eh", states.reference_energy);
    println!(
        "  Configurations:   {} (alpha occupied x beta virtual)",
        states.roots.configurations.len()
    );
    println!();

    let relative = states.roots.relative_to_lowest_ev();
    let multiplicity = states.multiplicities();
    crate::advanced::records::collect(|out| {
        let rows = states.roots.energies.iter().enumerate().map(|(i, e)| {
            serde_json::json!({
                "root": i + 1, "energy_hartree": e,
                "energy_ev": e * crate::advanced::HARTREE_TO_EV,
                "total_energy_hartree": states.total_energies[i],
                "spin_squared": states.spin_squared[i], "multiplicity": multiplicity[i],
            })
        }).collect();
        out.insert("excitations".into(), serde_json::Value::Array(rows));
    });
    println!(
        "  All states below are spin-flipped states at M_S = {:.1}. The reference determinant \
         is not among them.",
        states.magnetic_quantum_number
    );
    println!(
        "  State   E - E(ref) / Eh     Total / Eh      E - E(1) / eV    <S^2>   Mult"
    );
    for (index, energy) in states.roots.energies.iter().enumerate() {
        println!(
            "  {:>5}   {:>15.9}   {:>13.8}   {:>13.4}   {:>6.3}   {:>4}",
            index + 1,
            energy,
            states.total_energies[index],
            relative[index],
            states.spin_squared[index],
            multiplicity[index]
        );
    }
    println!();
    println!(
        "  The first column is measured from the high-spin reference determinant, so the lowest \
         state is normally negative -- it is the ground state lying below the reference. The \
         third column is what to compare with an excitation energy."
    );

    // Intensities out of the lowest state, which is the spectrum a spin-flip
    // calculation is usually run for.
    let transitions = spin_flip_absorption(molecule, reference, &states.roots)?;
    if !transitions.is_empty() {
        let target_ms = states.magnetic_quantum_number;
        println!();
        println!("  Spin-flip absorption from state 1");
        println!(
            "  Every transition below is between two spin-flipped states, which all share M_S = {target_ms:.1}."
        );
        println!(
            "  The high-spin reference is only the vacuum the configuration interaction is built on; it never appears"
        );
        println!(
            "  as an endpoint. A transition from it would change M_S, and the electric dipole operator cannot do that."
        );
        println!();
        println!(
            "  Transition     Energy / eV   Wavelength / nm       D^2 / au^2   Oscillator strength"
        );
        for transition in &transitions {
            let wavelength = transition
                .wavelength_nanometres()
                .map(|value| format!("{value:.1}"))
                .unwrap_or_else(|| "-".to_string());
            println!(
                "     1 -> {:<2}     {:>11.6}   {:>15}   {:>14.8}   {:>19.9}",
                transition.to + 1,
                transition.energy_ev(),
                wavelength,
                transition.dipole_strength,
                transition.oscillator_strength
            );
        }
        println!();
        println!(
            "  Transition dipole signs are arbitrary -- each eigenvector's phase is -- so only \
             magnitudes are comparable between programs."
        );
        // The states in this manifold differ in total spin even though they
        // share M_S, so most of these transitions are spin-forbidden and their
        // intensity is borrowed entirely through spin contamination. Saying so
        // beside the table is what stops a reader treating a 1e-5 oscillator
        // strength as a weak band rather than as a forbidden one.
        let mixed = states
            .spin_squared
            .iter()
            .skip(1)
            .any(|value| (value - states.spin_squared[0]).abs() > 0.5);
        if mixed {
            println!(
                "  Note: the states above share M_S but differ in total spin, so a transition \
                 between two of them is"
            );
            println!(
                "  spin-forbidden and carries intensity only through the spin contamination \
                 <S^2> records. Oscillator"
            );
            println!(
                "  strengths of 1e-5 to 1e-3 are forbidden transitions, not weak allowed ones, \
                 and they track the target's"
            );
            println!(
                "  <S^2> rather than its orbital character. Exact spin eigenfunctions would give \
                 exactly zero."
            );
        }
    }
    Ok(())
}
