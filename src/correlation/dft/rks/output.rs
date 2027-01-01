//! Human-readable restricted Kohn-Sham convergence and result tables.

use crate::solver::fock_build_report::FockBuild;
use crate::utils::frontier_orbital_table::frontier_orbital_table;
use crate::utils::calculation_output::{print_major_section, print_scf_converged_banner};

use super::options::RksOptions;
use super::result::{RksIteration, RksResult};

pub(super) fn print_header(
    electrons: usize,
    occupied: usize,
    aos: usize,
    grid_points: usize,
    cached_aos: bool,
    functional_name: &str,
    options: &RksOptions,
    fock_build: &FockBuild<'_>,
) {
    print_major_section(&format!(
        "RKS {functional_name} self-consistent-field calculation"
    ));
    println!("Functional:                 {functional_name}");
    println!(
        "Basis representation:       {}",
        options.basis_representation.name()
    );
    println!(
        "ERI algorithm:              {}",
        options.eri_algorithm.name()
    );
    fock_build.print();
    println!("Electrons:                  {electrons}");
    println!("Doubly occupied orbitals:   {occupied}");
    println!("Atomic orbitals:            {aos}");
    println!("Fock matrix dimension:      {aos} x {aos}");
    println!(
        "Radial grid:                {} points, {}",
        options.grid.radial_points,
        options.grid.radial_scheme.name()
    );
    println!(
        "Angular grid:               {} Lebedev points",
        options.grid.angular_points
    );
    println!(
        "Angular pruning:            {}",
        options.grid.pruning.description()
    );
    println!("Molecular grid points:      {grid_points}");
    println!(
        "Becke radius adjustment:    {}",
        options.grid.radius_adjustment.name()
    );
    println!(
        "Grid weight cutoff:         {:.3e}",
        options.grid.weight_cutoff
    );
    println!(
        "Initial guess:              {}",
        options.initial_guess.name()
    );
    println!("Fermi smearing:             disabled (integer occupations)");
    println!(
        "SCF accelerator:            {}",
        if options.use_diis {
            options.scf_accelerator.name()
        } else {
            "none"
        }
    );
    println!(
        "AO values cached:           {}",
        if cached_aos { "yes" } else { "no" }
    );
    println!(
        "Energy tolerance:           {:.3e} Hartree",
        options.energy_tolerance
    );
    println!(
        "Density RMS tolerance:      {:.3e}",
        options.density_tolerance
    );
    println!();
    println!("---------------------------------------------------------------------------------------------------------------");
    println!(" Iter     Total Energy (Eh)      Delta E (Eh)       RMS Delta P      RMS Commutator      Grid Electrons");
    println!("---------------------------------------------------------------------------------------------------------------");
}

pub(super) fn print_iteration(iteration: &RksIteration) {
    if iteration.iteration == 1 {
        println!(
            "{:5}  {:20.12}  {:>16}  {:16.6e}  {:18.6e}  {:18.10}",
            iteration.iteration,
            iteration.total_energy,
            "-",
            iteration.density_rms,
            iteration.commutator_rms,
            iteration.integrated_electron_count,
        );
    } else {
        println!(
            "{:5}  {:20.12}  {:16.6e}  {:16.6e}  {:18.6e}  {:18.10}",
            iteration.iteration,
            iteration.total_energy,
            iteration.energy_change,
            iteration.density_rms,
            iteration.commutator_rms,
            iteration.integrated_electron_count,
        );
    }
}

pub(super) fn print_result(result: &RksResult) {
    let scf_energy = result.electronic_energy + result.nuclear_repulsion_energy;
    println!("---------------------------------------------------------------------------------------------------------------");
    print_scf_converged_banner("RKS", result.iterations);
    println!(
        "Electronic energy:        {:>18.10} Hartree",
        result.electronic_energy
    );
    println!(
        "Nuclear repulsion energy: {:>18.10} Hartree",
        result.nuclear_repulsion_energy
    );
    println!(
        "Coulomb energy:           {:>18.10} Hartree",
        result.coulomb_energy
    );
    if let Some(crate::integrals::range_separated::CoulombKernel::Separated { omega, short_range, long_range }) = result.range_separation {
        println!("Range-separated exchange: omega={omega:.8} bohr^-1, SR={:.3}%, LR={:.3}%", 100.0*short_range,100.0*long_range);
        println!("Exact exchange (SR+LR):   {:>18.10} Hartree", result.exact_exchange_energy);
    } else if result.exact_exchange_fraction > 0.0 {
        println!(
            "Exact exchange ({:5.1}%): {:>18.10} Hartree",
            100.0 * result.exact_exchange_fraction,
            result.exact_exchange_energy
        );
    }
    println!(
        "Exchange-correlation:     {:>18.10} Hartree",
        result.xc_energy
    );
    if result.nonlocal_correlation_energy != 0.0 {
        println!("VV10 nonlocal (in XC):    {:>18.10} Hartree", result.nonlocal_correlation_energy);
    }
    if result.molecular_corrections.chg_enabled {
        println!("CHG dispersion (wB97X-D): {:>18.10} Hartree",result.molecular_corrections.chg_energy);
    }
    if result.molecular_corrections.d3_enabled {
        println!(
            "D3 dispersion:          {:>18.10} Hartree",
            result.molecular_corrections.d3_energy
        );
    }
    if result.molecular_corrections.d4_enabled {
        println!(
            "D4 dispersion:          {:>18.10} Hartree",
            result.molecular_corrections.d4_energy
        );
    }
    if result.molecular_corrections.gcp_enabled {
        // This one module delivers the geometric-counterpoise term and/or
        // the short-range basis (SRB) correction depending on the requested
        // level, so the label names both: for B97-3c, for instance, the gCP
        // term is zero by construction (Table I of J. Chem. Phys. 148,
        // 064104 (2018) lists gCP as "No") and this number is purely SRB.
        println!(
            "gCP/SRB correction:     {:>18.10} Hartree",
            result.molecular_corrections.gcp_energy
        );
    }
    println!("SCF energy:               {:>18.10} Hartree", scf_energy);
    println!("------------------------------------------------------");
    println!(
        "Total energy (all terms): {:>18.10} Hartree",
        result.total_energy
    );
    println!("======================================================");
    println!(
        "Grid electron count:      {:>18.10}",
        result.integrated_electron_count
    );
    println!();
    print!(
        "{}",
        frontier_orbital_table(&result.orbital_energies, result.occupied_orbitals, 2)
    );
    println!();
    println!("Timings");
    println!(
        "One-electron integrals:       {:10.3} s",
        result.timings.one_electron_integral_seconds
    );
    println!(
        "AO ERI build:                 {:10.3} s",
        result.timings.ao_eri_build_seconds
    );
    println!(
        "Molecular grid:               {:10.3} s",
        result.timings.molecular_grid_seconds
    );
    println!(
        "AO grid preparation:          {:10.3} s",
        result.timings.ao_grid_preparation_seconds
    );
    println!(
        "Initial guess:                {:10.3} s",
        result.timings.initial_guess_seconds
    );
    println!(
        "Coulomb construction:         {:10.3} s",
        result.timings.coulomb_build_seconds
    );
    if result.timings.exact_exchange_build_seconds > 0.0 {
        println!(
            "Hybrid J/K construction:      {:10.3} s",
            result.timings.exact_exchange_build_seconds
        );
    }
    println!(
        "AO evaluation on grid:        {:10.3} s",
        result.timings.ao_evaluation_seconds
    );
    if result.timings.fused_xc_seconds > 0.0 {
        println!("Fused XC integration:         {:10.3} s", result.timings.fused_xc_seconds);
    } else {
        println!("Density integration:          {:10.3} s", result.timings.density_integration_seconds);
        println!("Functional evaluation:        {:10.3} s", result.timings.functional_seconds);
        println!("XC matrix construction:       {:10.3} s", result.timings.xc_matrix_seconds);
    }
    if result.timings.tau_matrix_seconds > 0.0 {
        println!(
            "Tau matrix construction:      {:10.3} s",
            result.timings.tau_matrix_seconds
        );
    }
    if result.timings.molecular_correction_seconds > 0.0 {
        println!(
            "D3/gCP correction:           {:10.3} s",
            result.timings.molecular_correction_seconds
        );
    }
    println!(
        "Fock diagonalization:         {:10.3} s",
        result.timings.fock_diagonalization_seconds
    );
    if result.timings.scf_residual_seconds > 0.0 {
        println!("SCF residual evaluation:      {:10.3} s", result.timings.scf_residual_seconds);
        println!("SCF acceleration:             {:10.3} s", result.timings.scf_acceleration_seconds);
        println!("SCF density construction:     {:10.3} s", result.timings.scf_density_seconds);
    }
    println!(
        "Complete SCF phase:           {:10.3} s",
        result.timings.scf_seconds
    );
    println!(
        "Whole RKS:                    {:10.3} s",
        result.timings.total_seconds
    );
    println!();
}
