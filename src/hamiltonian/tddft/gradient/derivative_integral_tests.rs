//! Differentiate E0 and omega independently on a polar diatomic molecule.
//! The deliberately small 6-31G basis and fixed quadrature exercise the SCF
//! and transition domains, the restricted and unrestricted normalization
//! and the final one-dimensional expansion of the coupled subspace.

use super::{
    restricted_kohn_sham_excited_state_gradient, unrestricted_kohn_sham_excited_state_gradient,
};
use crate::correlation::dft::{DftTwoElectronMode, GridPruning, MolecularGridOptions, RksOptions};
use crate::correlation::rijk::RiJkOptions;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::hamiltonian::tddft::{
    ExactResponseMode, ExactResponseOptions, ExactSpinChannel, ResponseIntegralSource,
};
use crate::molecule::Molecule;
use anyhow::Result;

const JK: &str = "def2-universal-jkfit";
const J: &str = "def2-universal-jfit";
const PBE0: &str = "hyb_gga_xc_pbeh";

/// RKS HeH+ or doublet UKS HeH at 1 angstrom. All displacements are in
/// bohr. Tight SCF and response tolerances keep noise below the change
/// of the excitation energy when taking a 0.0002 bohr displacement.
fn setup(
    uks: bool,
    scf_aux: Option<&str>,
    response_aux: Option<&str>,
    mode: ExactResponseMode,
) -> (Molecule, RksOptions, ExactResponseOptions) {
    let mol = Molecule::new(
        "2
polar test
He 0 0 0
H 0 0 1
",
    )
    .charge(if uks { 0 } else { 1 })
    .multi(if uks { 2 } else { 1 })
    .basis("6-31g");
    let scf = RksOptions {
        two_electron_mode: match scf_aux {
            Some(name) => DftTwoElectronMode::Rijk(RiJkOptions {
                auxiliary_basis_name: name.into(),
            }),
            None => DftTwoElectronMode::Exact,
        },
        basis_representation: RhfBasisRepresentation::Spherical,
        energy_tolerance: 1e-12,
        density_tolerance: 1e-10,
        orbital_gradient_tolerance: 1e-11,
        grid_response: true,
        verbosity: 0,
        max_memory_mb: 1000,
        grid: MolecularGridOptions {
            radial_points: 22,
            angular_points: 50,
            pruning: GridPruning::None,
            ..Default::default()
        },
        ..Default::default()
    };
    let response = ExactResponseOptions {
        number_of_roots: Some(1),
        gradient_response_tolerance: 1e-10,
        zvector_tolerance: 1e-10,
        integral_source: match response_aux {
            Some(name) => ResponseIntegralSource::Fitted {
                auxiliary_basis: name.into(),
            },
            None => ResponseIntegralSource::Exact,
        },
        spin_channel: if uks {
            ExactSpinChannel::Unrestricted
        } else {
            ExactSpinChannel::Singlet
        },
        response_mode: mode,
        ..Default::default()
    };
    (mol, scf, response)
}

/// Each sign is a fresh electronic calculation. The total and excitation
/// derivatives are tested separately to prevent cancellation with an
/// error in the ground-state gradient. Energies in Eh, forces in Eh/bohr.
fn check(
    uks: bool,
    scf_aux: Option<&str>,
    response_aux: Option<&str>,
    mode: ExactResponseMode,
) -> Result<()> {
    let (mol, scf, response) = setup(uks, scf_aux, response_aux, mode);
    let aux = response_aux.unwrap_or(JK);
    let point = |dz: f64| -> Result<[f64; 4]> {
        let mut m = mol.clone();
        m.xyz[1][2] += dz;
        m.atom[1].coord = m.xyz[1];
        if uks {
            let r = unrestricted_kohn_sham_excited_state_gradient(
                &mut m, &scf, &response, PBE0, aux, 0,
            )?;
            Ok([
                r.ground_state_energy + r.excitation_energy,
                r.excitation_energy,
                r.total[1][2],
                r.excitation[1][2],
            ])
        } else {
            let r =
                restricted_kohn_sham_excited_state_gradient(&mut m, &scf, &response, PBE0, aux, 0)?;
            Ok([
                r.ground_state_energy + r.excitation_energy,
                r.excitation_energy,
                r.total[1][2],
                r.excitation[1][2],
            ])
        }
    };
    let h = 2e-4;
    let center = point(0.0)?;
    let plus = point(h)?;
    let minus = point(-h)?;
    for i in [0, 1] {
        let fd = (plus[i] - minus[i]) / (2.0 * h);
        let analytical = center[i + 2];
        assert!((fd-analytical).abs()<2e-6,
            "uks={uks} {scf_aux:?} {response_aux:?} {mode:?} component {i} energy FD {fd}, gradient {analytical}");
    }
    Ok(())
}

#[test]
fn exact_scf_fitted_response_differentiates_both_energies() -> Result<()> {
    // One root in a three-dimensional RKS space starts with two guesses.
    // Two residuals may add just the last independent direction.
    check(false, None, Some(JK), ExactResponseMode::Coupled)?;
    check(true, None, Some(JK), ExactResponseMode::Tda)
}

#[test]
fn exact_response_and_distinct_fits_keep_their_own_derivatives() -> Result<()> {
    check(false, None, None, ExactResponseMode::Tda)?;
    check(true, Some(JK), Some(J), ExactResponseMode::Coupled)
}

#[test]
fn derivative_basis_must_match_the_fitted_excitation() {
    let (mut mol, scf, response) = setup(false, None, Some(JK), ExactResponseMode::Tda);
    let err = restricted_kohn_sham_excited_state_gradient(&mut mol, &scf, &response, PBE0, J, 0)
        .expect_err("an inconsistent derivative fit must fail");
    assert!(
        err.to_string().contains("differs from the response basis"),
        "{err}"
    );
}

/// Isolate the integral domains without asking for an SCF solution of a
/// dissociated molecule. At the long distance, the SCF pair mask removes
/// negligible interatomic products. The response fit keeps every pair.
#[test]
fn shared_auxiliary_basis_reuses_only_an_identical_pair_domain() -> Result<()> {
    use super::super::integral_source::PreparedIntegrals;
    use super::derivative_integrals::separate_reference;

    let (_, scf, response) = setup(false, Some(JK), Some(JK), ExactResponseMode::Tda);
    for (distance, screened) in [(0.74, false), (24.0, true)] {
        let mol = Molecule::new(&format!(
            "2
pairs
H 0 0 0
H 0 0 {distance}
"
        ))
        .basis("6-31g");
        let fit = PreparedIntegrals::prepare(&mol, scf.basis_representation, None, &response)?;
        let other = separate_reference(&mol, &scf, None, &response.integral_source, &fit, JK)?;
        let PreparedIntegrals::Fitted(transition) = fit else {
            panic!("expected fitted response");
        };
        assert!(transition.pair_mask.is_none());
        assert_eq!(other.is_some(), screened);
        if let Some(PreparedIntegrals::Fitted(reference)) = other {
            let mask = reference
                .pair_mask
                .expect("a screened reference needs its own mask");
            assert!(mask.pair_active.iter().any(|keep| !keep));
        }
    }
    Ok(())
}
