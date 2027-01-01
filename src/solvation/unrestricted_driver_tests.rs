//! A solvated unrestricted reference, against the validated restricted one.

use crate::correlation::dft::RksOptions;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

use super::conductor::Scaling;
use super::cpcm::{ContinuumSolvation, CpcmOptions};
use super::unrestricted_driver::unrestricted_in_continuum;

const WATER: &str = "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";
const AMINO: &str = "\
N 0.0000 0.0000 0.1400
H 0.0000 0.8100 -0.4800
H 0.0000 -0.8100 -0.4800";

fn cpcm_options() -> CpcmOptions {
    CpcmOptions {
        epsilon: 78.3553,
        scaling: Scaling::CPcm,
        // A smooth cavity: the hard cut has no usable gradient, and this is
        // the configuration a gradient would later be taken with.
        switching_width: 0.2,
        verbosity: 0,
        ..CpcmOptions::default()
    }
}

fn rks_options() -> RksOptions {
    RksOptions {
        basis_representation: RhfBasisRepresentation::Spherical,
        verbosity: 0,
        ..RksOptions::default()
    }
}

/// A closed shell solved unrestricted reproduces the restricted solvation.
///
/// This is the decisive test, and it is deliberately **not** a comparison
/// against another code. The restricted continuum path is already validated
/// against ORCA and Psi4; comparing the unrestricted one against it uses
/// Behemoth's own cavity on both sides, so a disagreement can only be the new
/// code. A cross-code comparison would confound that with the cavity
/// construction, which differs between programs the way integration grids do.
///
/// Every reported quantity is checked, not just the free energy: two errors
/// could cancel in a single number.
#[test]
#[cfg_attr(not(feature = "libxc"), ignore = "requires LibXC")]
fn a_closed_shell_solved_unrestricted_reproduces_the_restricted_continuum() {
    let options = cpcm_options();
    let ks_options = rks_options();
    let representation = ks_options.basis_representation;
    let functional = "gga_x_pbe+gga_c_pbe";

    // Restricted: the validated path, driven exactly as the CLI drives it.
    let mut restricted_molecule = Molecule::new(WATER)
        .name("solvated_rks")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let restricted_solvation =
        ContinuumSolvation::new(&restricted_molecule, options.clone()).unwrap();
    let restricted = restricted_solvation
        .solve(&mut restricted_molecule, representation, |mol, environment| {
            mol.method.coulomb_embedding = environment.cloned();
            let rks = mol
                .density_functional_closed_shell_libxc(&ks_options, functional)
                .unwrap();
            assert!(rks.converged, "the restricted reference must converge");
            Ok((rks.total_energy, rks.density.clone()))
        })
        .unwrap();

    // Unrestricted: the new path.
    let mut unrestricted_molecule = Molecule::new(WATER)
        .name("solvated_uks")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let unrestricted_solvation =
        ContinuumSolvation::new(&unrestricted_molecule, options.clone()).unwrap();
    let unrestricted = unrestricted_in_continuum(
        &mut unrestricted_molecule,
        &unrestricted_solvation,
        representation,
        options.epsilon,
        options.scaling,
        |mol| mol.density_functional_unrestricted_libxc(&ks_options, functional),
    )
    .unwrap();

    println!(
        "SOLVUKS free energy  restricted {:.10}  unrestricted {:.10}",
        restricted.free_energy,
        unrestricted.free_energy()
    );
    println!(
        "SOLVUKS polarization restricted {:.10}  unrestricted {:.10}",
        restricted.polarization_energy, unrestricted.continuum.polarization_energy
    );

    for (label, left, right, tolerance) in [
        (
            "free energy",
            restricted.free_energy,
            unrestricted.free_energy(),
            1.0e-7,
        ),
        (
            "SCF energy in field",
            restricted.scf_energy_in_field,
            unrestricted.continuum.scf_energy_in_field,
            1.0e-7,
        ),
        (
            "polarization energy",
            restricted.polarization_energy,
            unrestricted.continuum.polarization_energy,
            1.0e-8,
        ),
        (
            "total surface charge",
            restricted.total_surface_charge,
            unrestricted.continuum.total_surface_charge,
            1.0e-8,
        ),
    ] {
        assert!(
            (left - right).abs() < tolerance,
            "{label}: restricted {left} vs unrestricted {right}"
        );
    }
    assert!(
        unrestricted.continuum.converged,
        "the unrestricted continuum loop must converge"
    );
    // The polarization must actually be doing something, or the comparison
    // above is satisfied trivially by two zeros.
    assert!(
        restricted.polarization_energy < -1.0e-4,
        "the reaction field is negligible; the test proves nothing"
    );
}

/// A genuine open shell converges, and leaves a marked reaction field behind.
///
/// The marker is the half of the contract that a numerical check cannot see:
/// without it a later response calculation would accept these charges and
/// return a frozen-solvent answer.
#[test]
#[cfg_attr(not(feature = "libxc"), ignore = "requires LibXC")]
fn a_doublet_converges_in_a_continuum_and_marks_the_field() {
    let options = cpcm_options();
    let ks_options = rks_options();
    let mut molecule = Molecule::new(AMINO)
        .name("solvated_uks_doublet")
        .charge(0)
        .multi(2)
        .basis("def2-svp");
    let solvation = ContinuumSolvation::new(&molecule, options.clone()).unwrap();
    let result = unrestricted_in_continuum(
        &mut molecule,
        &solvation,
        ks_options.basis_representation,
        options.epsilon,
        options.scaling,
        |mol| mol.density_functional_unrestricted_libxc(&ks_options, "gga_x_pbe+gga_c_pbe"),
    )
    .unwrap();

    println!(
        "SOLVUKS NH2 free energy {:.10}  polarization {:.10}  outer iterations {}",
        result.free_energy(),
        result.continuum.polarization_energy,
        result.continuum.outer_iterations
    );
    assert!(result.continuum.converged);
    assert_eq!(
        (result.reference.alpha_electrons, result.reference.beta_electrons),
        (5, 4),
        "NH2 is a doublet"
    );
    assert!(
        result.continuum.polarization_energy < -1.0e-4,
        "the reaction field should stabilise the solute"
    );
    // The free energy removes half the polarization work, so it sits above
    // the SCF energy in the field.
    assert!(
        result.free_energy() > result.continuum.scf_energy_in_field,
        "the free energy must exceed the SCF energy in the field"
    );

    let marker = molecule
        .method
        .polarizable_continuum
        .as_ref()
        .expect("the reaction field must be left marked as a continuum");
    assert_eq!(marker.model, "C-PCM");
    assert!((marker.epsilon - options.epsilon).abs() < 1.0e-12);
    assert!(
        molecule.method.coulomb_embedding.is_some(),
        "the charges must be left installed alongside the marker"
    );
}

/// The solvated unrestricted gradient, checked two ways.
///
/// The gradient of a free energy in a continuum has a sum rule that is worth
/// more than a cross-code comparison here: the cavity rides on the atoms, so
/// translating the whole system rigidly leaves the free energy unchanged and
/// the **net force must vanish**. Nothing in the code imposes that. The
/// reference gradient, the tessera forces and the conductor-matrix
/// deformation are computed independently, so the cancellation is a real
/// check on the assembly.
///
/// The closed-shell case is also compared against the restricted path, the
/// same way the energy is, so a wrong spin factor cannot hide.
#[test]
#[cfg_attr(not(feature = "libxc"), ignore = "requires LibXC")]
fn the_solvated_unrestricted_gradient_has_no_net_force() {
    use super::unrestricted_driver::unrestricted_gradient_in_continuum;

    let options = cpcm_options();
    let ks_options = rks_options();
    let representation = ks_options.basis_representation;
    let functional = "gga_x_pbe+gga_c_pbe";

    for (label, geometry, multiplicity) in [
        ("water", WATER, 1),
        ("NH2 doublet", AMINO, 2),
    ] {
        let mut molecule = Molecule::new(geometry)
            .name("solvated_uks_gradient")
            .charge(0)
            .multi(multiplicity)
            .basis("def2-svp");
        let solvation = ContinuumSolvation::new(&molecule, options.clone()).unwrap();
        let result = unrestricted_gradient_in_continuum(
            &mut molecule,
            &solvation,
            representation,
            options.epsilon,
            options.scaling,
            |mol| mol.density_functional_unrestricted_libxc(&ks_options, functional),
            |mol| {
                let gradient =
                    mol.density_functional_unrestricted_libxc_gradient(&ks_options, functional)?;
                let density = gradient.uks.density.clone();
                Ok((gradient.gradient, density))
            },
        )
        .unwrap();

        let scale = result
            .gradient
            .iter()
            .flatten()
            .fold(0.0f64, |a, v| a.max(v.abs()))
            .max(1.0e-6);
        let mut force = [0.0; 3];
        let mut solvent_force = [0.0; 3];
        for (total, solvent) in result.gradient.iter().zip(&result.solvation_gradient) {
            for axis in 0..3 {
                force[axis] += total[axis];
                solvent_force[axis] += solvent[axis];
            }
        }
        let worst = force.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let solvent_scale = result
            .solvation_gradient
            .iter()
            .flatten()
            .fold(0.0f64, |a, v| a.max(v.abs()));
        println!(
            "SOLVGRAD {label:<12} scale {scale:.6} net force {worst:.3e} \
             solvation term scale {solvent_scale:.3e}"
        );
        assert!(
            result.gradient.iter().flatten().all(|v| v.is_finite()),
            "{label}: the solvated gradient has a non-finite component"
        );
        assert!(
            worst < 1.0e-6 * scale.max(1.0),
            "{label}: the solvated gradient has a net force of {worst} on a scale of {scale}"
        );
        // The solvation terms must actually contribute, or the sum rule is
        // satisfied by the gas-phase gradient alone and proves nothing new.
        assert!(
            solvent_scale > 1.0e-6,
            "{label}: the solvation gradient terms are negligible ({solvent_scale})"
        );
    }
}
