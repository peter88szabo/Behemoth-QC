//! Excitation energies in a polarizable continuum, against ORCA.
//!
//! The solvent term in the response kernel is already validated to `1e-12` by
//! `solvation::response_tests`, which checks that it is the derivative of the
//! solvation operator. What is checked here is the **wiring**: that it is added
//! in the right place, with the right sign and no stray factor, and that the
//! two solvation treatments do what they claim.
//!
//! The comparison is against ORCA's LR-CPCM. Exact agreement is not expected
//! and is not the point: cavity construction differs between programs the way
//! integration grids do, so a few millihartree of difference is the floor. A
//! wrong sign or a missing factor of two would show up as an order of
//! magnitude, not as a cavity difference.

use ndarray::Array2;

use super::integral_source::PreparedIntegrals;
use super::stratmann::{solve_stratmann, StratmannOptions};
use super::types::{ExactReferenceMethod, ExactResponseMode, ExactResponseOptions};
use super::unrestricted_coupled_operator::UnrestrictedAoCoupledOperator;
use crate::correlation::dft::functionals::LibxcHybridGga;
use crate::correlation::dft::{
    MolecularGrid, PreparedGgaXcIntegrator, RksOptions,
};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;
use crate::solvation::conductor::Scaling;
use crate::solvation::cpcm::{ContinuumSolvation, CpcmOptions};
use crate::solvation::{unrestricted_in_continuum, ReactionFieldResponse, SolventResponse};

const WATER: &str = "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";
const XC: &str = "hyb_gga_xc_b3lyp";

/// The lowest excitation energies of water, optionally in a continuum.
fn water_excitations(treatment: Option<SolventResponse>, roots: usize) -> Vec<f64> {
    water_excitations_for(XC, treatment, roots)
}

/// As [`water_excitations`], for a chosen functional.
fn water_excitations_for(
    specification: &str,
    treatment: Option<SolventResponse>,
    roots: usize,
) -> Vec<f64> {
    let representation = RhfBasisRepresentation::Spherical;
    let ks_options = RksOptions {
        basis_representation: representation,
        verbosity: 0,
        ..RksOptions::default()
    };
    let cpcm = CpcmOptions {
        epsilon: 78.3553,
        scaling: Scaling::CPcm,
        switching_width: 0.2,
        verbosity: 0,
        ..CpcmOptions::default()
    };
    let mut molecule = Molecule::new(WATER)
        .name("continuum_response")
        .charge(0)
        .multi(1)
        .basis("def2-svp");

    // The reference: gas phase, or converged self-consistently with the field.
    let uks = match treatment {
        None => molecule
            .density_functional_unrestricted_libxc(&ks_options, specification)
            .unwrap(),
        Some(_) => {
            let solvation = ContinuumSolvation::new(&molecule, cpcm.clone()).unwrap();
            unrestricted_in_continuum(
                &mut molecule,
                &solvation,
                representation,
                cpcm.epsilon,
                cpcm.scaling,
                |mol| mol.density_functional_unrestricted_libxc(&ks_options, specification),
            )
            .unwrap()
            .reference
        }
    };
    assert!(uks.converged);

    let response_options = ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        solvent_response: treatment,
        ..ExactResponseOptions::default()
    };
    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        uks.basis_representation,
        uks.packed_ao_electron_repulsion_integrals.as_ref(),
        &response_options,
    )
    .unwrap();
    let hybrid = LibxcHybridGga::new(specification).unwrap();
    let exact_exchange = hybrid.exact_exchange_fraction();
    let grid = MolecularGrid::build(&molecule, &ks_options.grid).unwrap();
    let integrator = PreparedGgaXcIntegrator::new(
        &molecule,
        uks.basis_representation,
        grid,
        hybrid,
        ks_options.max_memory_mb,
    )
    .unwrap();

    let field = treatment.map(|treatment| {
        let solvation = ContinuumSolvation::new(&molecule, cpcm.clone()).unwrap();
        ReactionFieldResponse::new(
            &mut molecule.clone(),
            solvation.cavity(),
            representation,
            cpcm.epsilon,
            cpcm.scaling,
            treatment,
        )
        .unwrap()
    });

    let alpha_density = uks.alpha_density.clone();
    let beta_density = uks.beta_density.clone();
    let operator = UnrestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Gga,
        &uks.alpha_orbital_energies,
        &uks.beta_orbital_energies,
        uks.alpha_electrons,
        uks.beta_electrons,
        &uks.alpha_molecular_orbitals,
        &uks.beta_molecular_orbitals,
        &integrals,
        exact_exchange,
        |alpha: &Array2<f64>, beta: &Array2<f64>| {
            integrator.apply_unrestricted_kernel(&alpha_density, &beta_density, alpha, beta)
        },
    )
    .unwrap();
    let operator = match &field {
        None => operator,
        Some(field) => {
            operator.with_reaction_field(|density: &Array2<f64>| field.apply(density))
        }
    };

    let solution = solve_stratmann(
        &operator,
        // The unrestricted spectrum of a closed shell interleaves triplets and
        // singlets; asking for plenty and filtering below is simpler than
        // guessing the pattern.
        roots * 3,
        &StratmannOptions {
            tolerance: 1.0e-9,
            ..StratmannOptions::default()
        },
    )
    .unwrap();
    solution.excitation_energies.to_vec()
}

/// A continuum shifts the excitation energies, and the two treatments differ.
///
/// ORCA 6.1.1, water/def2-SVP, LibXC B3LYP, full RPA, CPCM(water). Its lowest
/// **singlet** roots:
///
/// | environment | root 1 |
/// |---|---|
/// | gas | 0.279200 |
/// | CPCM, non-equilibrium | 0.298410 |
/// | CPCM, equilibrium | 0.297145 |
///
/// Three things are asserted, in increasing strength. The solvent must shift
/// the excitation by roughly what ORCA finds, which would fail by an order of
/// magnitude on a wrong factor. The non-equilibrium result must lie *above*
/// the equilibrium one, which is a sign check that no magnitude comparison
/// makes. And the two must differ by a few millihartree rather than being
/// accidentally identical, which would mean the optical dielectric never
/// reached the solver.
#[test]
#[cfg_attr(not(feature = "libxc"), ignore = "requires LibXC")]
fn a_continuum_shifts_the_excitation_energies_like_orca() {
    // ORCA's singlet roots; Behemoth's unrestricted spectrum also contains the
    // triplets, which lie below, so the comparison takes the lowest root above
    // the gas-phase triplet rather than the lowest root outright.
    const ORCA_GAS: f64 = 0.279200;
    const ORCA_NON_EQUILIBRIUM: f64 = 0.298410;
    const ORCA_EQUILIBRIUM: f64 = 0.297145;

    // A closed shell solved unrestricted interleaves triplets and singlets,
    // and the lowest state of water in this basis is the triplet. The gas
    // spectrum below makes the assignment unambiguous -- roots 1, 4 and 5 are
    // 0.279239, 0.350124 and 0.362693 against ORCA's singlets 0.279200,
    // 0.350067 and 0.362918 -- so the lowest singlet is the second root, and
    // the solvent shifts preserve that ordering.
    const LOWEST_SINGLET: usize = 1;
    let lowest_singlet = |energies: &[f64]| -> f64 { energies[LOWEST_SINGLET] };

    let spectrum = water_excitations(None, 4);
    println!(
        "CONTINUUM gas spectrum {}",
        spectrum
            .iter()
            .take(8)
            .map(|v| format!("{v:.6}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let gas = lowest_singlet(&spectrum);
    let non_equilibrium = lowest_singlet(&water_excitations(
        Some(SolventResponse::NonEquilibrium {
            optical_epsilon: 1.7764,
        }),
        3,
    ));
    let equilibrium = lowest_singlet(&water_excitations(Some(SolventResponse::Equilibrium), 3));

    println!("CONTINUUM gas          {gas:.6} (orca {ORCA_GAS:.6})");
    println!(
        "CONTINUUM non-equilib  {non_equilibrium:.6} (orca {ORCA_NON_EQUILIBRIUM:.6})"
    );
    println!("CONTINUUM equilibrium  {equilibrium:.6} (orca {ORCA_EQUILIBRIUM:.6})");
    println!(
        "CONTINUUM solvent shift {:.6} (orca {:.6})",
        non_equilibrium - gas,
        ORCA_NON_EQUILIBRIUM - ORCA_GAS
    );

    // The cavity differs from ORCA's, so a few millihartree is the floor.
    for (label, value, reference) in [
        ("gas", gas, ORCA_GAS),
        ("non-equilibrium", non_equilibrium, ORCA_NON_EQUILIBRIUM),
        ("equilibrium", equilibrium, ORCA_EQUILIBRIUM),
    ] {
        assert!(
            (value - reference).abs() < 8.0e-3,
            "{label}: Behemoth {value:.6} vs ORCA {reference:.6}"
        );
    }

    // The solvent shift itself, which is what the new term contributes to.
    let shift = non_equilibrium - gas;
    let orca_shift = ORCA_NON_EQUILIBRIUM - ORCA_GAS;
    assert!(
        (shift - orca_shift).abs() < 4.0e-3,
        "the solvent shift is {shift:.6}, ORCA finds {orca_shift:.6}"
    );

    // Sign: freezing the orientational polarization leaves a stiffer solvent
    // for the excitation, so the non-equilibrium root lies above.
    assert!(
        non_equilibrium > equilibrium,
        "the non-equilibrium root ({non_equilibrium:.6}) should lie above the equilibrium one \
         ({equilibrium:.6})"
    );
    assert!(
        (non_equilibrium - equilibrium).abs() > 1.0e-4,
        "the two treatments gave nearly the same answer, so the optical dielectric never \
         reached the solver"
    );

    // The sharpest statement available: a **triplet** has no total density
    // change, so the continuum cannot respond to it and the two treatments
    // must agree exactly. If the term were contracted with a single spin block
    // rather than the spin sum, this is where it would show.
    let triplet_non_equilibrium = water_excitations(
        Some(SolventResponse::NonEquilibrium {
            optical_epsilon: 1.7764,
        }),
        3,
    )[0];
    let triplet_equilibrium = water_excitations(Some(SolventResponse::Equilibrium), 3)[0];
    println!(
        "CONTINUUM triplet non-equilib {triplet_non_equilibrium:.9} equilib \
         {triplet_equilibrium:.9}"
    );
    assert!(
        (triplet_non_equilibrium - triplet_equilibrium).abs() < 1.0e-9,
        "a triplet has no total density change, so the continuum must not respond to it, \
         but the two treatments gave {triplet_non_equilibrium} and {triplet_equilibrium}"
    );
}

/// The production spectrum entry point, against the same ORCA numbers the
/// hand-assembled path was checked with.
///
/// The hand-assembled test above proves the physics; this proves the entry
/// point a caller would actually use reaches it, including the family dispatch
/// that selects the exchange-correlation kernel.
#[test]
#[cfg_attr(not(feature = "libxc"), ignore = "requires LibXC")]
fn the_continuum_spectrum_entry_point_reproduces_the_hand_assembled_path() {
    use super::continuum_spectrum::unrestricted_excitations_in_continuum;
    use crate::solvation::cpcm::ContinuumSolvation;

    const ORCA_NON_EQUILIBRIUM: f64 = 0.298410;
    const LOWEST_SINGLET: usize = 1;

    let representation = RhfBasisRepresentation::Spherical;
    let ks_options = RksOptions {
        basis_representation: representation,
        verbosity: 0,
        ..RksOptions::default()
    };
    let cpcm = CpcmOptions {
        epsilon: 78.3553,
        scaling: Scaling::CPcm,
        switching_width: 0.2,
        verbosity: 0,
        ..CpcmOptions::default()
    };
    let treatment = SolventResponse::NonEquilibrium {
        optical_epsilon: 1.7764,
    };
    let response_options = ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        solvent_response: Some(treatment),
        ..ExactResponseOptions::default()
    };

    let mut molecule = Molecule::new(WATER)
        .name("continuum_spectrum_entry")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let solvation = ContinuumSolvation::new(&molecule, cpcm.clone()).unwrap();
    let spectrum = unrestricted_excitations_in_continuum(
        &mut molecule,
        &ks_options,
        &response_options,
        XC,
        &solvation,
        cpcm.epsilon,
        cpcm.scaling,
        treatment,
        4,
    )
    .expect("the continuum spectrum must solve");

    let singlet = spectrum.excitation_energies[LOWEST_SINGLET];
    println!(
        "CONTINUUM entry point singlet {singlet:.6} (orca {ORCA_NON_EQUILIBRIUM:.6}), \
         free energy {:.8}",
        spectrum.ground_state_free_energy
    );
    assert!(
        (singlet - ORCA_NON_EQUILIBRIUM).abs() < 8.0e-3,
        "the entry point gives {singlet:.6}, ORCA finds {ORCA_NON_EQUILIBRIUM:.6}"
    );
    assert_eq!(spectrum.treatment, treatment);
    assert!(
        spectrum.ground_state_free_energy < 0.0
            && spectrum.ground_state_free_energy.is_finite(),
        "the free energy in solution should be finite and negative"
    );
    assert_eq!(spectrum.excitation_energies.len(), 4);
    // Ordered, which a solver returning them unsorted would fail.
    for pair in spectrum.excitation_energies.windows(2) {
        assert!(pair[0] <= pair[1] + 1.0e-12, "the spectrum is not ordered");
    }
}

/// The spectrum entry point dispatches correctly across the functional ladder.
///
/// The dispatch picks a different exchange-correlation integrator per family,
/// and a wrong branch would either fail to build or silently use the wrong
/// kernel. Each rung is checked to produce a physical spectrum and, more
/// tellingly, to respond to the **choice of dielectric**: the equilibrium and
/// non-equilibrium treatments must give different singlets. If the reaction
/// field never reached the response, the two would coincide exactly, which is
/// the same signature the triplet check uses.
#[test]
#[cfg_attr(not(feature = "libxc"), ignore = "requires LibXC")]
fn the_continuum_spectrum_covers_every_functional_family() {
    use super::continuum_spectrum::unrestricted_excitations_in_continuum;
    use crate::solvation::cpcm::ContinuumSolvation;

    let representation = RhfBasisRepresentation::Spherical;
    let ks_options = RksOptions {
        basis_representation: representation,
        verbosity: 0,
        ..RksOptions::default()
    };
    let cpcm = CpcmOptions {
        epsilon: 78.3553,
        scaling: Scaling::CPcm,
        switching_width: 0.2,
        verbosity: 0,
        ..CpcmOptions::default()
    };

    for specification in [
        "lda_x+lda_c_vwn",
        "gga_x_pbe+gga_c_pbe",
        "hyb_gga_xc_b3lyp",
        "mgga_x_tpss+mgga_c_tpss",
    ] {
        let spectrum_for = |treatment: SolventResponse| -> Vec<f64> {
            let response_options = ExactResponseOptions {
                response_mode: ExactResponseMode::Coupled,
                solvent_response: Some(treatment),
                ..ExactResponseOptions::default()
            };
            let mut molecule = Molecule::new(WATER)
                .name("continuum_family")
                .charge(0)
                .multi(1)
                .basis("def2-svp");
            let solvation = ContinuumSolvation::new(&molecule, cpcm.clone()).unwrap();
            unrestricted_excitations_in_continuum(
                &mut molecule,
                &ks_options,
                &response_options,
                specification,
                &solvation,
                cpcm.epsilon,
                cpcm.scaling,
                treatment,
                3,
            )
            .unwrap_or_else(|error| {
                panic!("{specification}: the solvated spectrum failed: {error:#}")
            })
            .excitation_energies
        };

        let non_equilibrium = spectrum_for(SolventResponse::NonEquilibrium {
            optical_epsilon: 1.7764,
        });
        let equilibrium = spectrum_for(SolventResponse::Equilibrium);
        // The second root is the lowest singlet; the first is the triplet,
        // which by construction cannot respond to the continuum.
        let difference = non_equilibrium[1] - equilibrium[1];
        println!(
            "FAMILY {specification:<24} singlet non-eq {:.6} eq {:.6} difference {difference:.3e} \
             | triplet non-eq {:.6} eq {:.6}",
            non_equilibrium[1], equilibrium[1], non_equilibrium[0], equilibrium[0]
        );

        assert!(
            non_equilibrium
                .iter()
                .chain(equilibrium.iter())
                .all(|value| value.is_finite() && *value > 0.0),
            "{specification}: the solvated spectrum is not physical"
        );
        assert!(
            difference > 1.0e-4,
            "{specification}: the two dielectrics gave the same singlet ({difference:.3e}), so \
             the reaction field may not have reached the response"
        );
        // The triplet must be untouched by the choice of dielectric, for every
        // family: it carries no total density change.
        assert!(
            (non_equilibrium[0] - equilibrium[0]).abs() < 1.0e-9,
            "{specification}: the triplet responded to the continuum, which it cannot do"
        );
    }
}
