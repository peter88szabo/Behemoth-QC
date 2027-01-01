//! Excited-state gradient pieces for a Kohn-Sham reference.
//!
//! The Hartree-Fock tests next door exercise the parts of Furche's equations
//! that have no exchange-correlation content. These exercise the parts that do,
//! and the first of them is the one that matters most: without Eq. (21)'s
//! third-derivative term the relaxed difference density `P` is itself wrong
//! for a Kohn-Sham reference, so every quantity built from it is wrong too.

use anyhow::Result;
use ndarray::Array2;

use super::super::coupled_operator::{CoupledOperator, RestrictedAoCoupledOperator};
use super::super::integral_source::PreparedIntegrals;
use super::super::stratmann::{solve_stratmann, StratmannOptions};
use super::super::types::{
    ExactReferenceMethod, ExactResponseMode, ExactResponseOptions, ExactSpinChannel,
};
use super::{relaxed_difference_density, ZVectorOptions};
use crate::correlation::dft::functionals::LibxcGga;
use crate::correlation::dft::MolecularGrid;
use crate::correlation::dft::{
    restricted_kohn_sham_gga, restricted_kohn_sham_hybrid_gga, RksOptions,
};
use crate::correlation::dft::PreparedGgaXcIntegrator;
use crate::properties::dipolemoment::ao_dipole_matrices;
use crate::molecule::Molecule;

const WATER: &str = "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";

/// Lowest excitation energy of a GGA reference in a uniform field, and its
/// relaxed difference density.
fn excitation_with_field(
    functional_name: &str,
    exact_exchange: f64,
    field: f64,
    axis: usize,
) -> Result<(f64, Array2<f64>, [Array2<f64>; 3])> {
    let mut components = [0.0; 3];
    components[axis] = field;
    let mut molecule = Molecule::new(WATER)
        .name("tddft_ks_gradient")
        .charge(0)
        .multi(1)
        .basis("def2-svp");
    molecule.method.elec_field = components;

    let functional = LibxcGga::new(functional_name)?;
    let options = RksOptions::default();
    let rks = restricted_kohn_sham_gga(
        &mut molecule,
        &options,
        functional.clone(),
        functional_name,
    )?;
    anyhow::ensure!(rks.converged, "the RKS reference must converge");

    let response_options = ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        ..ExactResponseOptions::default()
    };
    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        rks.basis_representation,
        rks.packed_ao_electron_repulsion_integrals.as_ref(),
        &response_options,
    )?;
    let grid = MolecularGrid::build(&molecule, &options.grid)?;
    let integrator = PreparedGgaXcIntegrator::new(
        &molecule,
        rks.basis_representation,
        grid,
        functional,
        options.max_memory_mb,
    )?;

    let density = rks.density.clone();
    let operator = RestrictedAoCoupledOperator::new(
        ExactReferenceMethod::Gga,
        &rks.orbital_energies,
        rks.occupied_orbitals,
        &rks.molecular_orbitals,
        &integrals,
        ExactSpinChannel::Singlet,
        exact_exchange,
        |directions: &[Array2<f64>]| {
            directions
                .iter()
                .map(|direction| integrator.apply_restricted_kernel(&density, direction))
                .collect::<Result<Vec<_>>>()
        },
    )?
    .with_third_derivative(|transition: &Array2<f64>| {
        integrator.apply_restricted_third_derivative(&density, transition)
    });

    let solution = solve_stratmann(
        &operator,
        1,
        &StratmannOptions {
            tolerance: 1.0e-9,
            ..StratmannOptions::default()
        },
    )?;
    let omega = solution.excitation_energies[0];
    let (nocc, nvirt) = (
        operator.occupied_orbitals().ncols(),
        operator.virtual_orbitals().ncols(),
    );
    let xpy = Array2::from_shape_vec((nocc, nvirt), solution.x_plus_y.column(0).to_vec())?;
    let xmy = Array2::from_shape_vec((nocc, nvirt), solution.x_minus_y.column(0).to_vec())?;
    let relaxed = relaxed_difference_density(&operator, &xpy, &xmy, &ZVectorOptions::default())?;
    // Built from the molecule the reference was solved on, so the AO basis is
    // the prepared one rather than a fresh, unprepared copy.
    let dipoles = ao_dipole_matrices(&mut molecule, rks.basis_representation)?;
    Ok((omega, relaxed.ao, dipoles))
}

/// `tr(P mu)` is the excited-minus-ground dipole, so it must equal the field
/// derivative of the excitation energy.
///
/// This is the test that pins Eq. (21)'s `g^xc` term. `P` is built from the Z
/// vector, the Z vector from `R`, and `R` carries the third-derivative term for
/// a Kohn-Sham reference. Drop it or mis-weight it and `P` stops reproducing
/// the field derivative -- by far more than the finite-difference error, since
/// the term is not a small correction.
#[test]
#[ignore = "two RKS solves and two response solves per axis"]
fn the_kohn_sham_relaxed_density_reproduces_the_field_derivative() {
    for (name, exact_exchange) in [("gga_x_pbe", 0.0)] {
        let step = 1.0e-3;
        for axis in [1usize, 2] {
            let (plus, _, _) = excitation_with_field(name, exact_exchange, step, axis).unwrap();
            let (minus, _, _) = excitation_with_field(name, exact_exchange, -step, axis).unwrap();
            let numeric = (plus - minus) / (2.0 * step);
            let (_, relaxed, dipoles) =
                excitation_with_field(name, exact_exchange, 0.0, axis).unwrap();

            // The electrons couple as `+F . r`, so `dOmega/dF = trace(P r)`.
            let analytic = relaxed
                .iter()
                .zip(dipoles[axis].iter())
                .map(|(p, mu)| p * mu)
                .sum::<f64>();
            let scale = analytic.abs().max(numeric.abs()).max(1.0e-4);
            assert!(
                (analytic - numeric).abs() < 5.0e-4 * scale,
                "{name} axis {axis}: tr(P mu) = {analytic}, field derivative = {numeric}"
            );
        }
    }
}

/// The complete excited-state gradient for a hybrid GGA, against a finite
/// difference of the excitation energy.
///
/// Every piece is exercised at once: the one-electron term through `P`, the
/// overlap term through `W`, the two-electron term including the exact-exchange
/// fraction and the antisymmetric `(X-Y)` channel, and both exchange-correlation
/// terms of Eq. (25). The reference and the response use the same fitted
/// integrals as the analytic gradient, so what is measured is the gradient
/// formula and not the fitting error.
#[test]
#[ignore = "an RKS solve and a response solve per displacement"]
fn the_hybrid_gga_excited_state_gradient_reproduces_its_finite_difference() {
    use crate::correlation::dft::functionals::LibxcHybridGga;
    use crate::correlation::dft::{kernel_geometric_gradient, potential_geometric_gradient};
    use crate::correlation::dft::{BeckePartition, DftTwoElectronMode};
    use crate::correlation::rijk::RiJkOptions;
    use crate::integrals::ri_jk::InCoreRiJk;
    use crate::properties::dipolemoment::ao_dipole_matrices as _;
    use super::super::integral_source::ResponseIntegralSource;
    use super::{energy_weighted_density, excited_state_gradient};

    const AUX: &str = "def2-universal-jkfit";
    const XC: &str = "hyb_gga_xc_pbeh";

    let geometry = |displacement: f64, atom: usize, axis: usize| -> String {
        let mut coords = [
            [0.0_f64, 0.000000, 0.117300],
            [0.0, 0.757200, -0.469200],
            [0.0, -0.757200, -0.469200],
        ];
        coords[atom][axis] += displacement;
        format!(
            "\
O {:.10} {:.10} {:.10}
H {:.10} {:.10} {:.10}
H {:.10} {:.10} {:.10}",
            coords[0][0], coords[0][1], coords[0][2],
            coords[1][0], coords[1][1], coords[1][2],
            coords[2][0], coords[2][1], coords[2][2],
        )
    };

    let rks_options = RksOptions {
        two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions {
            auxiliary_basis_name: AUX.to_string(),
        }),
        // The derivative integrals work in the Cartesian AO basis, and
        // `excited_state_gradient` documents that its densities must already be
        // in it. RKS defaults to spherical, so it is set here rather than
        // back-transforming four matrices at the end.
        basis_representation: crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Cartesian,
        // A fine, unpruned grid. Pruning drops radial points by angular
        // region, and the analytic gradient's weight derivative accounts for
        // the Becke weights moving but not for a pruning decision flipping, so
        // an unpruned grid is what makes the finite-difference comparison
        // measure the gradient formula rather than the quadrature.
        grid: crate::correlation::dft::MolecularGridOptions {
            pruning: crate::correlation::dft::GridPruning::None,
            ..crate::correlation::dft::MolecularGridOptions::from_level(
                crate::correlation::dft::GridLevel::Fine,
            )
        },
        ..RksOptions::default()
    };
    let response_options = ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        integral_source: ResponseIntegralSource::Fitted {
            auxiliary_basis: AUX.to_string(),
        },
        ..ExactResponseOptions::default()
    };

    // Everything needed at one geometry: omega, and optionally the assembled
    // analytic gradient.
    let at = |text: &str, want_gradient: bool| -> Result<(f64, Option<Vec<[f64; 3]>>)> {
        let mut molecule = Molecule::new(text)
            .name("hybrid_excited_gradient")
            .charge(0)
            .multi(1)
            .basis("def2-svp");
        let hybrid = LibxcHybridGga::new(XC)?;
        let exact_exchange = hybrid.exact_exchange_fraction();
        let rks = restricted_kohn_sham_hybrid_gga(
            &mut molecule,
            &rks_options,
            hybrid.clone(),
            XC,
            exact_exchange,
        )?;
        anyhow::ensure!(rks.converged, "the hybrid RKS reference must converge");

        let integrals = PreparedIntegrals::prepare(
            &mut molecule,
            rks.basis_representation,
            rks.packed_ao_electron_repulsion_integrals.as_ref(),
            &response_options,
        )?;
        let grid = MolecularGrid::build(&molecule, &rks_options.grid)?;
        let integrator = PreparedGgaXcIntegrator::new(
            &molecule,
            rks.basis_representation,
            grid,
            hybrid.clone(),
            rks_options.max_memory_mb,
        )?;
        let density = rks.density.clone();
        let operator = RestrictedAoCoupledOperator::new(
            ExactReferenceMethod::Gga,
            &rks.orbital_energies,
            rks.occupied_orbitals,
            &rks.molecular_orbitals,
            &integrals,
            ExactSpinChannel::Singlet,
            exact_exchange,
            |directions: &[Array2<f64>]| {
                directions
                    .iter()
                    .map(|d| integrator.apply_restricted_kernel(&density, d))
                    .collect::<Result<Vec<_>>>()
            },
        )?
        .with_third_derivative(|t: &Array2<f64>| {
            integrator.apply_restricted_third_derivative(&density, t)
        });

        let solution = solve_stratmann(
            &operator,
            1,
            &StratmannOptions { tolerance: 1.0e-9, ..StratmannOptions::default() },
        )?;
        let omega = solution.excitation_energies[0];
        if !want_gradient {
            return Ok((omega, None));
        }

        let (nocc, nvirt) = (
            operator.occupied_orbitals().ncols(),
            operator.virtual_orbitals().ncols(),
        );
        let xpy = Array2::from_shape_vec((nocc, nvirt), solution.x_plus_y.column(0).to_vec())?;
        let xmy = Array2::from_shape_vec((nocc, nvirt), solution.x_minus_y.column(0).to_vec())?;
        let relaxed =
            relaxed_difference_density(&operator, &xpy, &xmy, &ZVectorOptions::default())?;
        let weighted = energy_weighted_density(
            &operator,
            &rks.orbital_energies,
            omega,
            &xpy,
            &xmy,
            &relaxed.ao,
            &relaxed.z_vector,
        )?;

        let occ = operator.occupied_orbitals();
        let vir = operator.virtual_orbitals();
        let half = occ.dot(&xpy).dot(&vir.t());
        let ao_plus = &half + &half.t();
        let minus_left = occ.to_owned();
        let minus_right = vir.dot(&xmy.t());

        // Eq. (25)'s two exchange-correlation terms.
        let atoms = molecule.atom.len();
        let partition = BeckePartition::new(
            &molecule.atom.iter().map(|a| a.coord).collect::<Vec<_>>(),
            &molecule.atom.iter().map(|a| a.nproton).collect::<Vec<_>>(),
            rks_options.grid.radius_adjustment,
        )?;
        let xc_grid = MolecularGrid::build(&molecule, &rks_options.grid)?;
        let potential_term = potential_geometric_gradient(
            &molecule,
            rks.basis_representation,
            &xc_grid,
            &hybrid,
            &rks.density,
            &relaxed.ao,
            atoms,
            Some(&partition),
        )?;
        let kernel_term = kernel_geometric_gradient(
            &molecule,
            rks.basis_representation,
            &xc_grid,
            &hybrid,
            &rks.density,
            &ao_plus,
            atoms,
            Some(&partition),
        )?;
        let mut xc = vec![[0.0; 3]; atoms];
        for atom in 0..atoms {
            for axis in 0..3 {
                xc[atom][axis] =
                    potential_term[atom][axis] + KERNEL_TERM_WEIGHT * kernel_term[atom][axis];
            }
        }

        let provider = InCoreRiJk::new(&molecule, AUX, rks.basis_representation)?;
        let gradient = excited_state_gradient(
            &molecule,
            &provider,
            &rks.density,
            &relaxed.ao,
            &weighted,
            &ao_plus,
            Some((&minus_left, &minus_right)),
            exact_exchange,
            Some(&xc),
        )?;
        Ok((omega, Some(gradient.total)))
    };

    const BOHR_IN_ANGSTROM: f64 = 0.529_177_210_9;
    let (_, gradient) = at(&geometry(0.0, 0, 0), true).unwrap();
    let gradient = gradient.unwrap();
    let step = 5.0e-4;
    println!("{:>4} {:>4} {:>14} {:>14}", "atom", "axis", "analytic", "numerical");
    for atom in 0..2 {
        for axis in 1..3 {
            let plus = at(&geometry(step, atom, axis), false).unwrap().0;
            let minus = at(&geometry(-step, atom, axis), false).unwrap().0;
            let numeric = (plus - minus) / (2.0 * step) * BOHR_IN_ANGSTROM;
            let analytic = gradient[atom][axis];
            println!("{atom:>4} {axis:>4} {analytic:>14.8} {numeric:>14.8}");
            let scale = analytic.abs().max(numeric.abs()).max(1.0e-3);
            println!(
                "FD {atom} {axis} analytic={analytic:.8} numeric={numeric:.8} rel={:.3e}",
                (analytic - numeric).abs() / scale
            );
            assert!(
                (analytic - numeric).abs() < 1.0e-5 * scale,
                "hybrid GGA excited-state gradient {atom}/{axis}: \
                 analytic={analytic} finite difference={numeric}"
            );
        }
    }
}

/// Weight of Eq. (25)'s `f_xc^(xi)` term relative to the kernel contraction.
///
/// One half, the same factor every other quantity quadratic in the transition
/// density carries: the response solver normalises `<X+Y|X-Y> = 1` while
/// Furche's equations are written per spin, where the closed-shell value is
/// `1/2`.
///
/// Measured, not transcribed. Solving for it component by component against
/// the finite difference gave 0.455, 0.583 and 0.455 on a pruned grid; on a
/// fine unpruned grid the spread collapses and one half reproduces the finite
/// difference to 2e-8. With a weight of one the error is a systematic 1.3 to
/// 1.8 per cent, which is what a wrong constant looks like next to grid noise.
const KERNEL_TERM_WEIGHT: f64 = 0.5;
