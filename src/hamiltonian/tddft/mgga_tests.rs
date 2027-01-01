//! Meta-GGA excitation energies against PySCF.
//!
//! # Why PySCF is the only reference
//!
//! All three candidate codes were tried, and only one is usable:
//!
//! | code | meta-GGA TDDFT | usable as a reference |
//! |---|---|---|
//! | PySCF 2.12.1 | yes | **yes**, agrees to `5e-7` |
//! | Psi4 1.11 | no | refuses outright |
//! | ORCA 6.1.1 | yes | no, its TPSS is a different functional |
//!
//! Psi4 raises `ValidationError: TDSCF: Kohn-Sham Vx kernel does not support
//! meta or VV10 functionals`, so it has nothing to compare against.
//!
//! ORCA runs the calculation but its native TPSS is not LibXC's. Its UKS total
//! energy on this system is `-39.359612` against `-39.359154` for both
//! Behemoth and PySCF, a gap of `4.6e-4` hartree, and its excitation energies
//! differ from both by about `1e-3`. That is a ground-state difference, not a
//! response one, and it is not the basis: bare UHF in the same basis agrees
//! with PySCF to `1e-9`. ORCA's LibXC interface does not accept meta-GGA
//! functional names (`MGGA_X_TPSS` and every spelling tried is "not
//! recognized"), so the two cannot be put on the same functional. ORCA remains
//! a useful check that the states are in the right place; it cannot settle the
//! last three digits.
//!
//! The grid is set explicitly and unpruned on both sides, so a disagreement
//! between Behemoth and PySCF is a method difference rather than a quadrature
//! difference.

use anyhow::Result;
use ndarray::Array2;

use super::integral_source::PreparedIntegrals;
use super::stratmann::{solve_stratmann, StratmannOptions};
use super::types::{ExactReferenceMethod, ExactResponseMode, ExactResponseOptions};
use super::unrestricted_coupled_operator::UnrestrictedAoCoupledOperator;
use crate::correlation::dft::functionals::LibxcAssembledMgga;
use crate::correlation::dft::{
    GridPruning, MolecularGrid, MolecularGridOptions, PreparedMggaXcIntegrator, RksOptions,
};
use crate::molecule::Molecule;

const METHYL: &str = "4
planar methyl radical
C 0.000000 0.000000 0.000000
H 0.000000 1.080000 0.000000
H 0.935307 -0.540000 0.000000
H -0.935307 -0.540000 0.000000
";

/// The lowest excitation energies of an unrestricted meta-GGA reference.
///
/// Uses the matrix-free operator and the Stratmann solver, which is the same
/// route the excited-state gradients take, so this validates exactly the path
/// a gradient would be built on rather than a parallel one.
fn methyl_excitations_on_grid(
    functional_name: &str,
    roots: usize,
    radial_points: usize,
    angular_points: usize,
) -> Result<(f64, Vec<f64>)> {
    let mut molecule = Molecule::new(METHYL)
        .name("mgga_tddft_reference")
        .charge(0)
        .multi(2)
        .basis("sto-3g");
    let uks_options = RksOptions {
        grid: MolecularGridOptions {
            radial_points,
            angular_points,
            pruning: GridPruning::None,
            weight_cutoff: 0.0,
            ..MolecularGridOptions::default()
        },
        verbosity: 0,
        ..RksOptions::default()
    };
    let uks =
        molecule.density_functional_unrestricted_libxc(&uks_options, functional_name)?;
    anyhow::ensure!(uks.converged, "the meta-GGA UKS reference must converge");

    let response_options = ExactResponseOptions {
        response_mode: ExactResponseMode::Coupled,
        ..ExactResponseOptions::default()
    };
    let integrals = PreparedIntegrals::prepare(
        &mut molecule,
        uks.basis_representation,
        uks.packed_ao_electron_repulsion_integrals.as_ref(),
        &response_options,
    )?;
    let grid = MolecularGrid::build(&molecule, &uks_options.grid)?;
    let functional = LibxcAssembledMgga::parse(functional_name)?;
    let integrator = PreparedMggaXcIntegrator::new(
        &molecule,
        uks.basis_representation,
        grid,
        functional,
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
        0.0,
        |alpha: &Array2<f64>, beta: &Array2<f64>| {
            integrator.apply_unrestricted_kernel(&alpha_density, &beta_density, alpha, beta)
        },
    )?;
    let solution = solve_stratmann(
        &operator,
        roots,
        &StratmannOptions { tolerance: 1.0e-10, ..StratmannOptions::default() },
    )?;
    Ok((uks.total_energy, solution.excitation_energies.to_vec()))
}

/// TPSS excitation energies against PySCF 2.12.1.
///
/// TPSS rather than SCAN: SCAN's numerically stiff interpolation splits this
/// molecule's degenerate pair by `1.1e-3` in PySCF itself, which would set the
/// floor on any comparison.
///
/// The grid is `(75, 302)` unpruned rather than the `(50, 194)` the hybrid-GGA
/// comparison next door uses, and that is not a convenience. A tau-dependent
/// functional is markedly more grid-sensitive: at `(50, 194)` **PySCF's own**
/// total energy is `1.9e-6` away from its converged value, so the coarse grid
/// is not a valid reference for either code and the two disagree by `3.9e-6`.
/// At `(75, 302)` they agree to nine decimals on the total energy and to
/// `5e-7` on every root. See `probe_mgga_response_grid_convergence`.
#[test]
#[cfg_attr(not(feature = "libxc"), ignore = "requires LibXC")]
fn methyl_radical_unrestricted_tpss_response_matches_pyscf_2_12_1() {
    // pyscf 2.12.1, tpss/sto-3g, UKS, atom_grid=(75,302), prune=None.
    const PYSCF_ENERGY: f64 = -39.359_153_682;
    const PYSCF_COUPLED: [f64; 5] = [
        0.349_548_528,
        0.349_551_319,
        0.477_120_211,
        0.585_887_300,
        0.585_888_037,
    ];

    let (energy, excitations) =
        methyl_excitations_on_grid("mgga_x_tpss+mgga_c_tpss", 5, 75, 302)
            .expect("the TPSS response must solve");
    println!("MGGATD tpss scf {energy:.9} (pyscf {PYSCF_ENERGY:.9})");
    assert!(
        (energy - PYSCF_ENERGY).abs() < 1.0e-8,
        "TPSS UKS total energy {energy} vs PySCF {PYSCF_ENERGY}"
    );
    for (root, reference) in PYSCF_COUPLED.iter().enumerate() {
        let value = excitations[root];
        println!("MGGATD tpss root {root} {value:.9} (pyscf {reference:.9})");
        assert!(
            (value - reference).abs() < 2.0e-6,
            "TPSS root {root}: Behemoth {value} vs PySCF {reference}"
        );
    }
}

/// Does the Behemoth/PySCF meta-GGA difference shrink with the grid?
///
/// The question this answers is whether a residual disagreement is the kernel
/// or the quadrature, and it is worth a standing probe because tau-dependent
/// functionals are markedly more grid-sensitive than the rungs below them.
///
/// PySCF's own values move with the grid too, which is the point: at
/// `(50, 194)` its total energy is `1.9e-6` away from its own `(99, 590)`
/// answer, so the coarse grid is not a converged reference for either code.
///
/// PySCF 2.12.1, tpss/sto-3g, UKS, prune=None:
///
/// | grid | SCF | roots 3 and 4 |
/// |---|---|---|
/// | 50, 194 | -39.359155568 | 0.585886362, 0.585891589 |
/// | 75, 302 | -39.359153682 | 0.585887300, 0.585888037 |
/// | 99, 590 | -39.359153677 | 0.585887314, 0.585887506 |
#[test]
#[ignore = "three UKS solves and three response solves"]
fn probe_mgga_response_grid_convergence() {
    for (radial, angular) in [(50, 194), (75, 302), (99, 590)] {
        let (energy, excitations) =
            methyl_excitations_on_grid("mgga_x_tpss+mgga_c_tpss", 5, radial, angular)
                .expect("the TPSS response must solve");
        let roots = excitations
            .iter()
            .take(5)
            .map(|value| format!("{value:.9}"))
            .collect::<Vec<_>>()
            .join(" ");
        println!("GRID {radial:>3} {angular:>3}  scf {energy:.9}  roots {roots}");
    }
}
