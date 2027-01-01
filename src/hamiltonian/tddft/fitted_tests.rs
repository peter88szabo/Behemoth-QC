//! Fitted (RI-JK) response validation.
//!
//! Two distinct questions are asked here and must not be conflated.
//!
//! 1. *Response fitting error.* Running both integral sources against one
//!    identical set of converged orbitals isolates the error introduced by
//!    fitting the response integrals alone. This is the number that says how
//!    far a fitted spectrum sits from the exact spectrum of the same reference.
//! 2. *End-to-end availability.* An RI-JK SCF retains no four-centre integrals
//!    at all, so a fitted response must run from a reference that could not
//!    have served the exact path. That case also carries the ground-state
//!    fitting error, which is a property of the reference, not of this work.

use anyhow::Result;

use crate::correlation::dft::{
    DftTwoElectronMode, GridPruning, MolecularGridOptions, RksOptions,
};
use crate::correlation::rijk::RiJkOptions;
use crate::molecule::Molecule;

use super::integral_source::ResponseIntegralSource;
use super::{
    hybrid_gga_tddft_from_rks, ExactResponseMode, ExactResponseOptions, ExactResponseSolver,
    ExactSpinChannel,
};

const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
const AUXILIARY: &str = "def2-universal-jkfit";
const HARTREE_TO_EV: f64 = 27.211_386_245_988;

fn grid_options(two_electron_mode: DftTwoElectronMode) -> RksOptions {
    RksOptions {
        grid: MolecularGridOptions {
            radial_points: 75,
            angular_points: 302,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        two_electron_mode,
        verbosity: 0,
        ..RksOptions::default()
    }
}

fn response_options(
    mode: ExactResponseMode,
    integral_source: ResponseIntegralSource,
) -> ExactResponseOptions {
    ExactResponseOptions {
        response_mode: mode,
        spin_channel: ExactSpinChannel::Singlet,
        solver: ExactResponseSolver::Dense,
        number_of_roots: Some(5),
        integral_source,
        ..ExactResponseOptions::default()
    }
}

fn fitted() -> ResponseIntegralSource {
    ResponseIntegralSource::Fitted {
        auxiliary_basis: AUXILIARY.into(),
    }
}

/// Largest excitation-energy difference in eV over the compared roots.
fn maximum_root_difference_ev(left: &[f64], right: &[f64]) -> f64 {
    assert_eq!(left.len(), right.len(), "compared root counts differ");
    left.iter()
        .zip(right.iter())
        .map(|(&a, &b)| (a - b).abs() * HARTREE_TO_EV)
        .fold(0.0_f64, f64::max)
}

/// Both integral sources, one set of orbitals: this is the response fitting
/// error on its own, with no ground-state difference mixed in.
///
/// Checked for TDA and for the coupled equations, because the fitted blocks
/// enter A and B with different prefactors and an error confined to B would be
/// invisible in TDA alone.
///
/// Measured on this fixture: 2.703e-4 eV for TDA. Individual fitted integrals
/// differ from exact ones by ~4e-4 Eh (see `integrals::ri_to_mo`), so the
/// errors cancel by roughly two orders of magnitude on their way into an
/// excitation energy. The tolerance leaves headroom over the measurement
/// without admitting a difference that would matter chemically.
#[test]
fn fitted_response_matches_exact_response_from_identical_orbitals() -> Result<()> {
    let mut molecule = Molecule::new(WATER)
        .name("fitted_response_water")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let rks_options = grid_options(DftTwoElectronMode::Exact);
    let rks = molecule.density_functional_closed_shell_libxc(&rks_options, "hyb_gga_xc_pbeh")?;
    assert!(rks.converged, "the exact PBE0 reference must converge");

    for mode in [ExactResponseMode::Tda, ExactResponseMode::Coupled] {
        let exact = hybrid_gga_tddft_from_rks(
            &mut molecule,
            &rks,
            &rks_options,
            "hyb_gga_xc_pbeh",
            response_options(mode, ResponseIntegralSource::Exact),
        )?;
        let approximate = hybrid_gga_tddft_from_rks(
            &mut molecule,
            &rks,
            &rks_options,
            "hyb_gga_xc_pbeh",
            response_options(mode, fitted()),
        )?;
        let difference = maximum_root_difference_ev(
            &exact.excitation_energies,
            &approximate.excitation_energies,
        );
        assert!(
            difference < 2.0e-3,
            "{mode:?} fitted-versus-exact excitation difference = {difference:.3e} eV"
        );
    }
    Ok(())
}

/// The case the work exists for: the reference is an RI-JK SCF, so
/// `packed_ao_electron_repulsion_integrals` is `None` and the exact path cannot
/// run at all. The comparison here therefore includes the ground-state fitting
/// error as well, and its tolerance is correspondingly looser. Measured on this
/// fixture: 3.039e-4 eV, so the reference's own fitting error contributes about
/// as much again as the response fitting error does.
#[test]
fn fitted_response_runs_from_an_rijk_reference_without_exact_integrals() -> Result<()> {
    let mut molecule = Molecule::new(WATER)
        .name("fitted_response_water_rijk")
        .charge(0)
        .multi(1)
        .basis("def2-svp");

    let exact_options = grid_options(DftTwoElectronMode::Exact);
    let exact_reference =
        molecule.density_functional_closed_shell_libxc(&exact_options, "hyb_gga_xc_pbeh")?;
    let exact = hybrid_gga_tddft_from_rks(
        &mut molecule,
        &exact_reference,
        &exact_options,
        "hyb_gga_xc_pbeh",
        response_options(ExactResponseMode::Tda, ResponseIntegralSource::Exact),
    )?;

    let fitted_options = grid_options(DftTwoElectronMode::Rijk(RiJkOptions {
        auxiliary_basis_name: AUXILIARY.into(),
    }));
    let fitted_reference =
        molecule.density_functional_closed_shell_libxc(&fitted_options, "hyb_gga_xc_pbeh")?;
    assert!(fitted_reference.converged, "the RI-JK reference must converge");
    assert!(
        fitted_reference
            .packed_ao_electron_repulsion_integrals
            .is_none(),
        "an RI-JK reference must not retain four-centre integrals, or this test proves nothing"
    );

    let approximate = hybrid_gga_tddft_from_rks(
        &mut molecule,
        &fitted_reference,
        &fitted_options,
        "hyb_gga_xc_pbeh",
        response_options(ExactResponseMode::Tda, fitted()),
    )?;

    let difference =
        maximum_root_difference_ev(&exact.excitation_energies, &approximate.excitation_energies);
    assert!(
        difference < 3.0e-3,
        "RI-JK-reference fitted excitation difference = {difference:.3e} eV"
    );
    Ok(())
}

/// An RI-JK reference cannot serve the exact source, and the refusal must name
/// the fitted alternative rather than failing with a bare missing-data error.
#[test]
fn exact_source_on_an_rijk_reference_is_refused_with_actionable_guidance() -> Result<()> {
    let mut molecule = Molecule::new(WATER)
        .name("fitted_response_water_refusal")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let options = grid_options(DftTwoElectronMode::Rijk(RiJkOptions {
        auxiliary_basis_name: AUXILIARY.into(),
    }));
    let reference = molecule.density_functional_closed_shell_libxc(&options, "hyb_gga_xc_pbeh")?;
    let error = hybrid_gga_tddft_from_rks(
        &mut molecule,
        &reference,
        &options,
        "hyb_gga_xc_pbeh",
        response_options(ExactResponseMode::Tda, ResponseIntegralSource::Exact),
    )
    .expect_err("an RI-JK reference retains no exact integrals");
    let text = format!("{error:#}");
    assert!(text.contains("fitted"), "unexpected error: {text}");
    Ok(())
}

/// The matrix-free Davidson operator contracts AO integrals directly, so it
/// takes the fitted path through the low-rank transition-exchange kernel rather
/// than through MO blocks. Its roots must therefore be checked against the
/// *fitted* dense solve and not against the exact one: the comparison isolates
/// the solver, with the fitting approximation held fixed on both sides. Any
/// remaining difference is Davidson convergence, not fitting error.
#[test]
fn fitted_davidson_roots_match_the_fitted_dense_solve() -> Result<()> {
    let mut molecule = Molecule::new(WATER)
        .name("fitted_response_water_davidson")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    let rks_options = grid_options(DftTwoElectronMode::Rijk(RiJkOptions {
        auxiliary_basis_name: AUXILIARY.into(),
    }));
    let rks = molecule.density_functional_closed_shell_libxc(&rks_options, "hyb_gga_xc_pbeh")?;
    assert!(
        rks.packed_ao_electron_repulsion_integrals.is_none(),
        "the reference must retain no exact integrals, or the solvers are not both fitted"
    );

    let dense = hybrid_gga_tddft_from_rks(
        &mut molecule,
        &rks,
        &rks_options,
        "hyb_gga_xc_pbeh",
        response_options(ExactResponseMode::Tda, fitted()),
    )?;

    let mut davidson_options = response_options(ExactResponseMode::Tda, fitted());
    davidson_options.solver = ExactResponseSolver::Davidson;
    let davidson = hybrid_gga_tddft_from_rks(
        &mut molecule,
        &rks,
        &rks_options,
        "hyb_gga_xc_pbeh",
        davidson_options,
    )?;

    let roots = davidson.excitation_energies.len();
    assert_eq!(roots, dense.excitation_energies.len(), "root counts differ");
    let difference = maximum_root_difference_ev(
        &dense.excitation_energies[..roots],
        &davidson.excitation_energies,
    );
    assert!(
        difference < 1.0e-6,
        "fitted Davidson differs from the fitted dense solve by {difference:.3e} eV"
    );
    Ok(())
}

#[cfg(feature = "hermitian-toeplitz")]
#[path = "toeplitz_tests.rs"]
mod toeplitz;
