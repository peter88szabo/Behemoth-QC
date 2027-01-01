//! Simplified response from a density-fitted Kohn-Sham reference.
//!
//! sTDA and sTD-DFT build their kernel from Löwdin transition charges and a
//! damped monopole interaction. They never touch four-centre integrals, so an
//! RI-JK reference — which retains none — already satisfies everything the
//! adapter needs: overlap, orbital coefficients, orbital energies, the occupied
//! count and the functional's exact-exchange fraction.
//!
//! That means this capability exists by construction rather than by
//! implementation, which is exactly why it is pinned here. Nothing in the
//! simplified engine would fail loudly if a future change started requiring
//! retained integrals; the combination would simply stop being available, and
//! only a test says it must keep working.
//!
//! The differences measured below are ground-state differences. They are the
//! RI-JK reference's own fitting error reaching the spectrum through the
//! orbitals and their energies, not an approximation introduced by the
//! simplified response.

use anyhow::Result;

use crate::correlation::dft::{
    DftTwoElectronMode, GridPruning, MolecularGridOptions, RksOptions,
};
use crate::correlation::rijk::RiJkOptions;
use crate::molecule::Molecule;

use super::dft::stddft_spectrum_from_rks;
use super::types::{StddftOptions, StddftResponseMode};

const WATER: &str = "3
water
O 0.00000 0.00000 0.12008
H 0.00000 0.71604 -0.48061
H 0.00000 -0.71604 -0.48061
";
const AUXILIARY: &str = "def2-universal-jkfit";

fn rks_options(two_electron_mode: DftTwoElectronMode) -> RksOptions {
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

fn stddft_options(response_mode: StddftResponseMode, exact_exchange: f64) -> StddftOptions {
    StddftOptions {
        response_mode,
        exact_exchange,
        number_of_roots: Some(4),
        ..StddftOptions::default()
    }
}

/// Both simplified response modes must run from an RI-JK reference and land on
/// the same spectrum as the exact-backend reference, to within the ground-state
/// fitting error.
#[test]
fn simplified_response_runs_from_an_rijk_reference() -> Result<()> {
    for response_mode in [StddftResponseMode::Stda, StddftResponseMode::Stddft] {
        let mut molecule = Molecule::new(WATER)
            .name("stddft_rijk_water")
            .charge(0)
            .multi(1)
            .basis("def2-svp");

        let exact_reference = molecule
            .density_functional_closed_shell_libxc(
                &rks_options(DftTwoElectronMode::Exact),
                "hyb_gga_xc_pbeh",
            )?;
        let exact = stddft_spectrum_from_rks(
            &mut molecule,
            &exact_reference,
            stddft_options(response_mode, exact_reference.exact_exchange_fraction),
            "PBE0",
        )?;

        let fitted_reference = molecule.density_functional_closed_shell_libxc(
            &rks_options(DftTwoElectronMode::Rijk(RiJkOptions {
                auxiliary_basis_name: AUXILIARY.into(),
            })),
            "hyb_gga_xc_pbeh",
        )?;
        assert!(
            fitted_reference
                .packed_ao_electron_repulsion_integrals
                .is_none(),
            "an RI-JK reference must retain no four-centre integrals"
        );
        let fitted = stddft_spectrum_from_rks(
            &mut molecule,
            &fitted_reference,
            stddft_options(response_mode, fitted_reference.exact_exchange_fraction),
            "PBE0",
        )?;

        let exact_roots = exact.excitation_energies_ev();
        let fitted_roots = fitted.excitation_energies_ev();
        assert_eq!(
            exact_roots.len(),
            fitted_roots.len(),
            "{response_mode:?} returned a different number of roots"
        );
        let difference = exact_roots
            .iter()
            .zip(fitted_roots.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        // Closed-shell water is well separated, so the reference's fitting
        // error moves these roots by well under a millielectronvolt. Open-shell
        // references with near-degenerate frontier orbitals can move more; that
        // is a property of the RI-JK ground state, not of this path.
        assert!(
            difference < 5.0e-3,
            "{response_mode:?} RI-JK-reference difference = {difference:.3e} eV"
        );
    }
    Ok(())
}
