//! Vibronic analysis driven by Behemoth's own excited-state gradient.
//!
//! The unit tests next door check the algebra against closed forms on a
//! constructed system. This checks the whole chain on a real molecule: a
//! ground-state frequency calculation for the modes, an excited-state gradient
//! for the vertical slope, and the Franck-Condon analysis joining them.
//!
//! It is the only test that would catch the two halves disagreeing about
//! units, atom order, or geometry -- none of which the algebra tests can see,
//! because they never compute either quantity.

use crate::correlation::dft::{GridPruning, MolecularGridOptions, RksOptions};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::hamiltonian::tddft::{
    unrestricted_kohn_sham_excited_state_gradient, ExactResponseMode, ExactResponseOptions,
    ExactSpinChannel, ResponseIntegralSource,
};
use crate::molecule::{detect_linear, Molecule};
use crate::normalmode::fd_hessian::numerical_hessian_from_gradients;
use crate::normalmode::normal_modes;
use crate::normalmode::vibronic::franck_condon_activity;

const AUX: &str = "def2-universal-jkfit";
const WATER: &str = "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";

/// A Franck-Condon analysis of water's first excited state, end to end.
///
/// Water is the right system for this: its three vibrations are well
/// separated, and the lowest singlet is a dissociative `n -> sigma*` excitation
/// whose gradient is dominated by O-H stretching. The analysis should say so,
/// and it should account for essentially the whole gradient -- a large
/// unaccounted fraction would mean the gradient and the Hessian disagree about
/// the geometry, which is exactly the failure this test exists to catch.
#[test]
#[ignore = "a numerical Hessian plus an excited-state gradient per displacement"]
fn a_franck_condon_analysis_of_water_from_behemoth_gradients() {
    let uks_options = RksOptions {
        two_electron_mode: crate::correlation::dft::DftTwoElectronMode::Rijk(
            crate::correlation::rijk::RiJkOptions {
                auxiliary_basis_name: AUX.to_string(),
            },
        ),
        basis_representation: RhfBasisRepresentation::Cartesian,
        // The excited-state gradient differentiates the Becke weights, so the
        // ground-state half must too, and its own guard says so.
        grid_response: true,
        grid: MolecularGridOptions {
            pruning: GridPruning::None,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let response_options = ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        spin_channel: ExactSpinChannel::Unrestricted,
        integral_source: ResponseIntegralSource::Fitted {
            auxiliary_basis: AUX.to_string(),
        },
        ..ExactResponseOptions::default()
    };
    let functional = "gga_x_pbe+gga_c_pbe";
    // A closed shell solved unrestricted interleaves triplets and singlets;
    // the second root is the lowest singlet.
    const LOWEST_SINGLET: usize = 1;

    let mut molecule = Molecule::new(WATER)
        .name("vibronic_water")
        .charge(0)
        .multi(1)
        .basis("def2-svp");

    // Ground-state modes, from a numerical Hessian of the analytic
    // ground-state gradient.
    let coords_bohr: Vec<f64> = molecule
        .xyz
        .iter()
        .flat_map(|c| c.iter().copied())
        .collect();
    let masses = molecule.mass.clone();
    let ground_gradient = |coords: &[f64]| -> anyhow::Result<Vec<f64>> {
        let mut displaced = molecule.clone();
        for (atom, chunk) in displaced.xyz.iter_mut().zip(coords.chunks_exact(3)) {
            atom.copy_from_slice(chunk);
        }
        for (atom, chunk) in displaced.atom.iter_mut().zip(coords.chunks_exact(3)) {
            atom.coord.copy_from_slice(chunk);
        }
        let result =
            displaced.density_functional_unrestricted_libxc_gradient(&uks_options, functional)?;
        Ok(result.gradient.into_iter().flatten().collect())
    };
    let hessian =
        numerical_hessian_from_gradients(&coords_bohr, 5.0e-3, 0, ground_gradient).unwrap();
    let linear = detect_linear(&coords_bohr, 1.0e-6);
    let modes = normal_modes(&masses, &hessian, linear, &coords_bohr).unwrap();

    let vibrations: Vec<usize> = modes.positive_indices.clone();
    assert_eq!(
        vibrations.len(),
        3,
        "water has three vibrations; got {} positive modes",
        vibrations.len()
    );
    let frequencies_cm1: Vec<f64> = modes
        .frequencies_au
        .iter()
        .map(|value| value / super::CM1_TO_AU)
        .collect();
    let mut sorted: Vec<f64> = vibrations.iter().map(|&i| frequencies_cm1[i]).collect();
    sorted.sort_by(f64::total_cmp);
    println!("VIBRONIC ground-state frequencies (cm-1): {sorted:?}");
    // The bend near 1600 and the two stretches above 3000; generous bounds,
    // since the point is that the modes are sane, not that PBE is accurate.
    assert!(
        (1300.0..2000.0).contains(&sorted[0]),
        "the bend came out at {} cm-1",
        sorted[0]
    );
    assert!(
        sorted[1] > 3000.0 && sorted[2] > 3000.0,
        "the stretches came out at {} and {} cm-1",
        sorted[1],
        sorted[2]
    );

    // The excited-state gradient at the same geometry.
    let excited = unrestricted_kohn_sham_excited_state_gradient(
        &mut molecule,
        &uks_options,
        &response_options,
        functional,
        AUX,
        LOWEST_SINGLET,
    )
    .expect("the excited-state gradient must assemble");
    let gradient: Vec<f64> = excited.excitation.iter().flatten().copied().collect();

    let analysis = franck_condon_activity(
        &modes.modes,
        &frequencies_cm1,
        &gradient,
        &masses,
        &vibrations,
    )
    .expect("the Franck-Condon analysis must run");

    println!(
        "VIBRONIC omega {:.6} Eh, reorganisation {:.1} cm-1, unaccounted {:.2}%",
        excited.excitation_energy,
        analysis.reorganisation_cm1,
        100.0 * analysis.unaccounted_fraction
    );
    for mode in analysis.by_resonance_raman() {
        println!(
            "VIBRONIC   {:>8.1} cm-1  S = {:>8.4}  delta = {:>9.4}  lambda = {:>8.1} cm-1",
            mode.frequency_cm1, mode.huang_rhys, mode.displacement, mode.reorganisation_cm1
        );
    }

    // The three vibrations span every direction the gradient can point in,
    // apart from rigid motion, and an excitation exerts no net force. So
    // almost nothing should be left over.
    assert!(
        analysis.unaccounted_fraction < 0.05,
        "the vibrations account for only {:.1}% of the excited-state gradient; the gradient \
         and the Hessian may disagree about the geometry",
        100.0 * (1.0 - analysis.unaccounted_fraction)
    );
    assert!(
        analysis.reorganisation_cm1 > 100.0,
        "a dissociative excitation should reorganise more than {:.1} cm-1",
        analysis.reorganisation_cm1
    );
    // Symmetry: water is C2v and the lowest excitation preserves it, so the
    // antisymmetric stretch must carry no displacement while the symmetric one
    // does. This is the sharpest statement the test can make, and it would
    // fail on a wrong atom ordering or a transposed mode matrix.
    let antisymmetric = analysis
        .modes
        .iter()
        .max_by(|a, b| a.frequency_cm1.total_cmp(&b.frequency_cm1))
        .expect("three modes");
    let strongest = analysis.by_resonance_raman()[0];
    println!(
        "VIBRONIC antisymmetric stretch {:.1} cm-1 has S = {:.2e}; strongest mode is {:.1} cm-1",
        antisymmetric.frequency_cm1, antisymmetric.huang_rhys, strongest.frequency_cm1
    );
    assert!(
        antisymmetric.huang_rhys < 1.0e-6,
        "the antisymmetric stretch picked up S = {:.3e}, but a symmetry-preserving excitation \
         cannot displace it",
        antisymmetric.huang_rhys
    );

    // The normalised spectrum is what a plotting routine would take.
    let spectrum = analysis.normalised_resonance_raman();
    assert_eq!(spectrum.len(), 3);
    let peak = spectrum.iter().map(|(_, i)| *i).fold(0.0f64, f64::max);
    assert!(
        (peak - 1.0).abs() < 1.0e-12,
        "the spectrum is not normalised"
    );
}
