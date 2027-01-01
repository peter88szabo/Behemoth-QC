//! The open-shell excited-state gradient for a Kohn-Sham reference.
//!
//! This is the last piece of Furche Eq. (25) to be assembled: everything the
//! Hartree-Fock unrestricted tests cover, plus the three exchange-correlation
//! terms in their spin-polarized forms.
//!
//! Each of those three is validated on its own elsewhere, against a numerical
//! derivative of the quantity it differentiates:
//!
//! | term | where | against |
//! |---|---|---|
//! | `g^xc` in Eqs. (21) and (24) | `spin_gga_third_derivative` | the polarized kernel's lambda derivative |
//! | `V_xc^(xi) P` | `uks::kernel_gradient` | a displaced polarized potential |
//! | `f_xc^(xi) (X+Y)(X+Y)` | `uks::kernel_gradient` | a displaced polarized kernel |
//!
//! So what remains for this file is the assembly, and the one constant the
//! assembly introduces.

use anyhow::Result;
use ndarray::Array2;

use super::super::coupled_operator::CoupledOperator;
use super::super::integral_source::{PreparedIntegrals, ResponseIntegralSource};
use super::super::stratmann::{solve_stratmann, StratmannOptions};
use super::super::types::{ExactReferenceMethod, ExactResponseMode, ExactResponseOptions};
use super::super::unrestricted_coupled_operator::UnrestrictedAoCoupledOperator;
use super::{
    energy_weighted_density_spin, relaxed_difference_density_spin,
    unrestricted_excited_state_gradient, SpinBlocks, ZVectorOptions,
};
use crate::correlation::dft::functionals::LibxcHybridGga;
use crate::correlation::dft::{
    unrestricted_kernel_geometric_gradient, unrestricted_kohn_sham_hybrid_gga,
    unrestricted_potential_geometric_gradient, BeckePartition, DftTwoElectronMode, GridLevel,
    GridPruning, MolecularGrid, MolecularGridOptions, PreparedGgaXcIntegrator, RksOptions,
};
use crate::correlation::rijk::RiJkOptions;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::ri_jk::InCoreRiJk;
use crate::molecule::Molecule;

const AUX: &str = "def2-universal-jkfit";
const XC: &str = "hyb_gga_xc_pbeh";
const BOHR_IN_ANGSTROM: f64 = 0.529_177_210_9;

/// The production weight of Eq. (25)'s `f_xc^(xi)` term, re-exported here.
///
/// Deliberately **not** a second copy of the number. The measurement below is
/// what fixes this constant, so if the test carried its own `0.25` the
/// production path could drift away from it and the measurement would still
/// pass -- which is the exact failure the measurement exists to prevent.
use super::unrestricted_kohn_sham_driver::KERNEL_TERM_WEIGHT as UNRESTRICTED_KERNEL_TERM_WEIGHT;

/// Options shared by every geometry, so a displacement changes nothing else.
fn options() -> (RksOptions, ExactResponseOptions) {
    (
        RksOptions {
            two_electron_mode: DftTwoElectronMode::Rijk(RiJkOptions {
                auxiliary_basis_name: AUX.to_string(),
            }),
            // The derivative integrals work in the Cartesian AO basis.
            basis_representation: RhfBasisRepresentation::Cartesian,
            // Unpruned: the analytic gradient accounts for the Becke weights
            // moving but not for a pruning decision flipping, which otherwise
            // puts a floor of a few tenths of a per cent under the comparison.
            grid: MolecularGridOptions {
                pruning: GridPruning::None,
                ..MolecularGridOptions::from_level(GridLevel::Fine)
            },
            ..RksOptions::default()
        },
        ExactResponseOptions {
            response_mode: ExactResponseMode::Coupled,
            integral_source: ResponseIntegralSource::Fitted {
                auxiliary_basis: AUX.to_string(),
            },
            ..ExactResponseOptions::default()
        },
    )
}

/// One excitation energy of a hybrid-GGA UKS reference, and its gradient.
fn at_geometry(
    text: &str,
    charge: isize,
    multiplicity: usize,
    root: usize,
    want_gradient: bool,
) -> Result<(f64, Option<Vec<[f64; 3]>>)> {
    let (uks_options, response_options) = options();
    let mut molecule = Molecule::new(text)
        .name("uks_excited_gradient")
        .charge(charge)
        .multi(multiplicity)
        .basis("def2-svp");

    let hybrid = LibxcHybridGga::new(XC)?;
    let exact_exchange = hybrid.exact_exchange_fraction();
    let uks = unrestricted_kohn_sham_hybrid_gga(
        &mut molecule,
        &uks_options,
        hybrid.clone(),
        XC,
        exact_exchange,
    )?;
    anyhow::ensure!(uks.converged, "the hybrid UKS reference must converge");

    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        uks.basis_representation,
        uks.packed_ao_electron_repulsion_integrals.as_ref(),
        &response_options,
    )?;
    let grid = MolecularGrid::build(&molecule, &uks_options.grid)?;
    let integrator = PreparedGgaXcIntegrator::new(
        &molecule,
        uks.basis_representation,
        grid,
        hybrid.clone(),
        uks_options.max_memory_mb,
    )?;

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
    )?
    .with_third_derivative(|alpha: &Array2<f64>, beta: &Array2<f64>| {
        integrator.apply_unrestricted_third_derivative(&alpha_density, &beta_density, alpha, beta)
    });

    let solution = solve_stratmann(
        &operator,
        root + 1,
        &StratmannOptions { tolerance: 1.0e-9, ..StratmannOptions::default() },
    )?;
    let omega = solution.excitation_energies[root];
    if !want_gradient {
        return Ok((omega, None));
    }

    let x_plus_y = SpinBlocks::from_flat(
        &operator,
        &solution.x_plus_y.slice(ndarray::s![.., root..root + 1]).to_owned(),
    )?;
    let x_minus_y = SpinBlocks::from_flat(
        &operator,
        &solution.x_minus_y.slice(ndarray::s![.., root..root + 1]).to_owned(),
    )?;
    let relaxed = relaxed_difference_density_spin(
        &operator,
        &x_plus_y,
        &x_minus_y,
        &ZVectorOptions::default(),
    )?;
    let energies: Vec<&[f64]> = vec![&uks.alpha_orbital_energies, &uks.beta_orbital_energies];
    let weighted = energy_weighted_density_spin(
        &operator,
        &energies,
        omega,
        &x_plus_y,
        &x_minus_y,
        &relaxed.ao,
        &relaxed.z_vector,
    )?;

    let mut transition_plus = Vec::with_capacity(2);
    let mut transition_minus = Vec::with_capacity(2);
    for spin in 0..2 {
        let occupied = operator.occupied_orbitals_for(spin);
        let virtuals = operator.virtual_orbitals_for(spin);
        let half = occupied.dot(&x_plus_y.0[spin]).dot(&virtuals.t());
        transition_plus.push(&half + &half.t());
        transition_minus.push((occupied.to_owned(), virtuals.dot(&x_minus_y.0[spin].t())));
    }

    // Eq. (25)'s two exchange-correlation terms, on a grid rebuilt for this
    // geometry and with the Becke partition supplied so the quadrature weight
    // derivative is included.
    let atoms = molecule.atom.len();
    let partition = BeckePartition::new(
        &molecule.atom.iter().map(|a| a.coord).collect::<Vec<_>>(),
        &molecule.atom.iter().map(|a| a.nproton).collect::<Vec<_>>(),
        uks_options.grid.radius_adjustment,
    )?;
    let xc_grid = MolecularGrid::build(&molecule, &uks_options.grid)?;
    let potential_term = unrestricted_potential_geometric_gradient(
        &molecule,
        uks.basis_representation,
        &xc_grid,
        &hybrid,
        [&uks.alpha_density, &uks.beta_density],
        [&relaxed.ao[0], &relaxed.ao[1]],
        atoms,
        Some(&partition),
    )?;
    let kernel_term = unrestricted_kernel_geometric_gradient(
        &molecule,
        uks.basis_representation,
        &xc_grid,
        &hybrid,
        [&uks.alpha_density, &uks.beta_density],
        [&transition_plus[0], &transition_plus[1]],
        atoms,
        Some(&partition),
    )?;
    let mut exchange_correlation = vec![[0.0; 3]; atoms];
    for atom in 0..atoms {
        for axis in 0..3 {
            exchange_correlation[atom][axis] = potential_term[atom][axis]
                + UNRESTRICTED_KERNEL_TERM_WEIGHT * kernel_term[atom][axis];
        }
    }

    let provider = InCoreRiJk::new(&molecule, AUX, uks.basis_representation)?;
    let gradient = unrestricted_excited_state_gradient(
        &molecule,
        &provider,
        &[uks.alpha_density.clone(), uks.beta_density.clone()],
        &relaxed.ao,
        &weighted,
        &transition_plus,
        Some(&transition_minus),
        exact_exchange,
        Some(&exchange_correlation),
    )?;
    Ok((omega, Some(gradient.total)))
}

/// The hybrid-GGA open-shell excited-state gradient against a finite
/// difference.
///
/// Two references, for the two things that can go wrong:
///
/// | case | what it pins |
/// |---|---|
/// | water, root 1 | the closed-shell singlet, whose gradient the validated restricted hybrid path already gives |
/// | NH2 doublet | a genuine open shell, where the two spin blocks differ in size |
///
/// The closed-shell case is the sharper of the two because it has an exact
/// target rather than a finite difference, and it is what fixes
/// `UNRESTRICTED_KERNEL_TERM_WEIGHT`: a wrong constant there shows up as a
/// systematic per-cent-level error rather than as noise.
#[test]
#[ignore = "a UKS solve and a response solve per displacement"]
fn the_unrestricted_hybrid_gga_excited_state_gradient_reproduces_its_finite_difference() {
    let water = |displacement: f64, atom: usize, axis: usize| -> String {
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
    let amino = |displacement: f64, atom: usize, axis: usize| -> String {
        let mut coords = [
            [0.0_f64, 0.00, 0.14],
            [0.0, 0.81, -0.48],
            [0.0, -0.81, -0.48],
        ];
        coords[atom][axis] += displacement;
        format!(
            "\
N {:.10} {:.10} {:.10}
H {:.10} {:.10} {:.10}
H {:.10} {:.10} {:.10}",
            coords[0][0], coords[0][1], coords[0][2],
            coords[1][0], coords[1][1], coords[1][2],
            coords[2][0], coords[2][1], coords[2][2],
        )
    };

    let step = 5.0e-4;
    #[allow(clippy::type_complexity)]
    let cases: Vec<(&str, isize, usize, usize, Box<dyn Fn(f64, usize, usize) -> String>, Vec<(usize, usize)>)> = vec![
        ("water singlet", 0, 1, 1, Box::new(water), vec![(0, 2), (1, 1), (1, 2)]),
        ("NH2 doublet", 0, 2, 0, Box::new(amino), vec![(0, 2), (1, 1), (1, 2)]),
    ];

    for (label, charge, multiplicity, root, geometry, components) in cases {
        let (_, gradient) =
            at_geometry(&geometry(0.0, 0, 0), charge, multiplicity, root, true).unwrap();
        let gradient = gradient.unwrap();
        for (atom, axis) in components {
            let plus = at_geometry(&geometry(step, atom, axis), charge, multiplicity, root, false)
                .unwrap()
                .0;
            let minus = at_geometry(&geometry(-step, atom, axis), charge, multiplicity, root, false)
                .unwrap()
                .0;
            let numeric = (plus - minus) / (2.0 * step) * BOHR_IN_ANGSTROM;
            let analytic = gradient[atom][axis];
            let scale = analytic.abs().max(numeric.abs()).max(1.0e-3);
            println!(
                "UKSFD {label:<15} {atom} {axis} {analytic:>14.8} {numeric:>14.8} rel={:.3e}",
                (analytic - numeric).abs() / scale
            );
            assert!(
                (analytic - numeric).abs() < 1.0e-5 * scale,
                "unrestricted hybrid-GGA excited-state gradient, {label} {atom}/{axis}: \
                 analytic={analytic} finite difference={numeric}"
            );
        }
    }
}

/// Both exchange-correlation gradient terms, unrestricted against restricted,
/// for the same closed-shell singlet.
///
/// This is what fixes `UNRESTRICTED_KERNEL_TERM_WEIGHT`, and it is measured
/// rather than reasoned about. The two terms are expected to behave
/// *differently*, which is the point of checking both:
///
/// | term | expected ratio | why |
/// |---|---|---|
/// | `V_xc^(xi) P` | 1 | `P` carries no transition normalisation |
/// | `f_xc^(xi)` | 2 | all four spin combinations contribute |
///
/// A single check on the assembled sum would not separate them.
#[test]
#[ignore = "one restricted and one unrestricted hybrid solve"]
fn the_unrestricted_kernel_term_against_the_restricted_one() {
    use super::super::coupled_operator::RestrictedAoCoupledOperator;
    use super::super::types::ExactSpinChannel;
    use super::relaxed_difference_density;
    use crate::correlation::dft::{
        kernel_geometric_gradient, potential_geometric_gradient, restricted_kohn_sham_hybrid_gga,
    };

    const WATER: &str =
        "\
O 0.0000 0.0000 0.1173
H 0.0000 0.7572 -0.4692
H 0.0000 -0.7572 -0.4692";
    // A default grid, not the fine unpruned one the finite-difference test
    // needs. This test takes no finite difference: it compares two paths on
    // the *same* grid, so grid quality cancels and the fine grid would only
    // make it seven times slower.
    let (mut ks_options, response_options) = options();
    ks_options.grid = MolecularGridOptions::default();

    let partition_and_grid = |molecule: &Molecule| {
        let partition = BeckePartition::new(
            &molecule.atom.iter().map(|a| a.coord).collect::<Vec<_>>(),
            &molecule.atom.iter().map(|a| a.nproton).collect::<Vec<_>>(),
            ks_options.grid.radius_adjustment,
        )
        .unwrap();
        let grid = MolecularGrid::build(molecule, &ks_options.grid).unwrap();
        (partition, grid)
    };

    // ---- restricted singlet ----
    let (restricted_potential, restricted_kernel, rks_density, rks_p, rks_oracle) = {
        let mut molecule = Molecule::new(WATER).name("rks_fxc").charge(0).multi(1).basis("def2-svp");
        let hybrid = LibxcHybridGga::new(XC).unwrap();
        let exact_exchange = hybrid.exact_exchange_fraction();
        let rks = restricted_kohn_sham_hybrid_gga(
            &mut molecule, &ks_options, hybrid.clone(), XC, exact_exchange,
        )
        .unwrap();
        let integrals = PreparedIntegrals::prepare(
            &mut molecule,
            rks.basis_representation,
            rks.packed_ao_electron_repulsion_integrals.as_ref(),
            &response_options,
        )
        .unwrap();
        let grid = MolecularGrid::build(&molecule, &ks_options.grid).unwrap();
        let integrator = PreparedGgaXcIntegrator::new(
            &molecule, rks.basis_representation, grid, hybrid.clone(), ks_options.max_memory_mb,
        )
        .unwrap();
        let density = rks.density.clone();
        let nao = rks.density.nrows();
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
        )
        .unwrap()
        .with_third_derivative(|t: &Array2<f64>| {
            integrator.apply_restricted_third_derivative(&density, t)
        });
        let solution = solve_stratmann(
            &operator, 1,
            &StratmannOptions { tolerance: 1.0e-9, ..StratmannOptions::default() },
        )
        .unwrap();
        println!("KTERM omega restricted {:.10}", solution.excitation_energies[0]);
        let (nocc, nvirt) =
            (operator.occupied_orbitals().ncols(), operator.virtual_orbitals().ncols());
        let xpy =
            Array2::from_shape_vec((nocc, nvirt), solution.x_plus_y.column(0).to_vec()).unwrap();
        let xmy =
            Array2::from_shape_vec((nocc, nvirt), solution.x_minus_y.column(0).to_vec()).unwrap();
        let relaxed =
            relaxed_difference_density(&operator, &xpy, &xmy, &ZVectorOptions::default()).unwrap();
        let occ = operator.occupied_orbitals();
        let vir = operator.virtual_orbitals();
        let half = occ.dot(&xpy).dot(&vir.t());
        let ao_plus = &half + &half.t();
        let (partition, xc_grid) = partition_and_grid(&molecule);
        let _ = nao;
        let potential = potential_geometric_gradient(
            &molecule,
            rks.basis_representation,
            &xc_grid,
            &hybrid,
            &rks.density,
            &relaxed.ao,
            molecule.atom.len(),
            Some(&partition),
        )
        .unwrap();
        let kernel = kernel_geometric_gradient(
            &molecule,
            rks.basis_representation,
            &xc_grid,
            &hybrid,
            &rks.density,
            &ao_plus,
            molecule.atom.len(),
            Some(&partition),
        )
        .unwrap();
        let oracle = {
            let grid = MolecularGrid::build(&molecule, &ks_options.grid).unwrap();
            let integrator = PreparedGgaXcIntegrator::new(
                &molecule, rks.basis_representation, grid, hybrid.clone(),
                ks_options.max_memory_mb,
            )
            .unwrap();
            let xc = integrator.integrate(&rks.density).unwrap().xc_matrix;
            (&relaxed.ao * &xc).sum()
        };
        (potential, kernel, rks.density.clone(), relaxed.ao.clone(), oracle)
    };

    // ---- the same state, solved unrestricted (root 1 is the singlet) ----
    let (unrestricted_potential, unrestricted_kernel, uks_density, uks_p, uks_oracle) = {
        let mut molecule = Molecule::new(WATER).name("uks_fxc").charge(0).multi(1).basis("def2-svp");
        let hybrid = LibxcHybridGga::new(XC).unwrap();
        let exact_exchange = hybrid.exact_exchange_fraction();
        let uks = unrestricted_kohn_sham_hybrid_gga(
            &mut molecule, &ks_options, hybrid.clone(), XC, exact_exchange,
        )
        .unwrap();
        let integrals = PreparedIntegrals::prepare(
            &mut molecule,
            uks.basis_representation,
            uks.packed_ao_electron_repulsion_integrals.as_ref(),
            &response_options,
        )
        .unwrap();
        let grid = MolecularGrid::build(&molecule, &ks_options.grid).unwrap();
        let integrator = PreparedGgaXcIntegrator::new(
            &molecule, uks.basis_representation, grid, hybrid.clone(), ks_options.max_memory_mb,
        )
        .unwrap();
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
            |a: &Array2<f64>, b: &Array2<f64>| {
                integrator.apply_unrestricted_kernel(&alpha_density, &beta_density, a, b)
            },
        )
        .unwrap()
        .with_third_derivative(|a: &Array2<f64>, b: &Array2<f64>| {
            integrator.apply_unrestricted_third_derivative(&alpha_density, &beta_density, a, b)
        });
        let solution = solve_stratmann(
            &operator, 2,
            &StratmannOptions { tolerance: 1.0e-9, ..StratmannOptions::default() },
        )
        .unwrap();
        println!("KTERM omega unrestricted {:.10}", solution.excitation_energies[1]);
        let x_plus_y = SpinBlocks::from_flat(
            &operator,
            &solution.x_plus_y.slice(ndarray::s![.., 1..2]).to_owned(),
        )
        .unwrap();
        let x_minus_y = SpinBlocks::from_flat(
            &operator,
            &solution.x_minus_y.slice(ndarray::s![.., 1..2]).to_owned(),
        )
        .unwrap();
        let relaxed = relaxed_difference_density_spin(
            &operator,
            &x_plus_y,
            &x_minus_y,
            &ZVectorOptions::default(),
        )
        .unwrap();
        let mut transition = Vec::with_capacity(2);
        for spin in 0..2 {
            let occ = operator.occupied_orbitals_for(spin);
            let vir = operator.virtual_orbitals_for(spin);
            let half = occ.dot(&x_plus_y.0[spin]).dot(&vir.t());
            transition.push(&half + &half.t());
        }
        let (partition, xc_grid) = partition_and_grid(&molecule);
        let potential = unrestricted_potential_geometric_gradient(
            &molecule,
            uks.basis_representation,
            &xc_grid,
            &hybrid,
            [&uks.alpha_density, &uks.beta_density],
            [&relaxed.ao[0], &relaxed.ao[1]],
            molecule.atom.len(),
            Some(&partition),
        )
        .unwrap();
        let kernel = unrestricted_kernel_geometric_gradient(
            &molecule,
            uks.basis_representation,
            &xc_grid,
            &hybrid,
            [&uks.alpha_density, &uks.beta_density],
            [&transition[0], &transition[1]],
            molecule.atom.len(),
            Some(&partition),
        )
        .unwrap();
        let oracle = {
            let grid = MolecularGrid::build(&molecule, &ks_options.grid).unwrap();
            let integrator = PreparedGgaXcIntegrator::new(
                &molecule, uks.basis_representation, grid, hybrid.clone(),
                ks_options.max_memory_mb,
            )
            .unwrap();
            let result = integrator
                .integrate_unrestricted(&uks.alpha_density, &uks.beta_density)
                .unwrap();
            (&relaxed.ao[0] * &result.alpha_xc_matrix).sum()
                + (&relaxed.ao[1] * &result.beta_xc_matrix).sum()
        };
        let total_density = &uks.alpha_density + &uks.beta_density;
        let total_p = &relaxed.ao[0] + &relaxed.ao[1];
        (potential, kernel, total_density, total_p, oracle)
    };

    // Where a difference can come from, before attributing it to the gradient.
    let deviation = |a: &Array2<f64>, b: &Array2<f64>| {
        a.iter().zip(b.iter()).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()))
    };
    println!(
        "KTERM density deviation {:.3e}  P deviation {:.3e}",
        deviation(&rks_density, &uks_density),
        deviation(&rks_p, &uks_p)
    );
    println!(
        "KTERM oracle restricted {rks_oracle:.10} unrestricted {uks_oracle:.10} ratio {:.6}",
        uks_oracle / rks_oracle
    );

    // Water lies in the yz plane, so only z is usable on the oxygen.
    for (label, restricted, unrestricted, expected) in [
        (
            "potential",
            restricted_potential[0][2],
            unrestricted_potential[0][2],
            1.0,
        ),
        ("kernel", restricted_kernel[0][2], unrestricted_kernel[0][2], 2.0),
    ] {
        let ratio = unrestricted / restricted;
        println!(
            "KTERM {label:<10} restricted {restricted:.8} unrestricted {unrestricted:.8} \
             ratio {ratio:.6} (expected {expected})"
        );
        assert!(
            (ratio - expected).abs() < 1.0e-4,
            "the unrestricted {label} term is {ratio}x the restricted one at equal weight, \
             expected {expected}x"
        );
    }
    // The restricted kernel term is applied at one half, so the unrestricted
    // weight is that divided by the measured ratio.
    let implied = 0.5 / (unrestricted_kernel[0][2] / restricted_kernel[0][2]);
    println!("KTERM implied weight {implied:.6}");
    assert!(
        (UNRESTRICTED_KERNEL_TERM_WEIGHT - implied).abs() < 1.0e-4,
        "UNRESTRICTED_KERNEL_TERM_WEIGHT is {UNRESTRICTED_KERNEL_TERM_WEIGHT} but the \
         measured ratio requires {implied}"
    );
}
