//! The UNOSLGPT2 calculation from a converged M_S = 0 UHF result.

use std::time::Instant;

use anyhow::{bail, Result};
use ndarray::Array2;

use super::integrals::MoIntegrals;
use super::options::{OccupiedOrbitalChoice, UnoslgptIntegrals, UnoslgptOptions, VirtualPartitioning};
use super::orbitals::{doubly_occupied, rotate_doubly_occupied};
use super::partition::{partition_from_uhf, GeminalPartition};
use super::pt2::Pt2;
use super::reference::{open_singlet_weight, solve_reference, SlgReference};
use super::result::{GeminalReport, UnoslgptResult};
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfEriAlgorithm, RhfOptions, UhfResult};
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::numeric::linalg::{Backend, LinAlg};

/// Runs UNOSLGPT2 on a converged M_S = 0 UHF determinant of `molecule`.
pub fn unoslgpt(molecule: &mut Molecule, uhf: &UhfResult, options: &UnoslgptOptions) -> Result<UnoslgptResult> {
    let started = Instant::now();
    let linalg = LinAlg::new(Backend::Auto)?;
    let mut partition = partition_from_uhf(uhf, options.split_threshold, &linalg)?;
    let factors = integral_factors(molecule, uhf, &options.integrals)?;
    let with_v2 = matches!(options.virtual_partitioning, VirtualPartitioning::V2) || options.report_both_partitionings;
    let triplet_geminal = if options.triplet {
        let split = partition.split_subspaces();
        if split.is_empty() {
            bail!("a triplet SLG root needs at least one split UNO pair");
        }
        split.into_iter().min_by(|&a, &b| {
            partition.overlaps[a].partial_cmp(&partition.overlaps[b]).unwrap_or(std::cmp::Ordering::Equal)
        })
    } else {
        None
    };

    let build = |partition: &GeminalPartition| {
        MoIntegrals::new(
            &factors,
            &uhf.core_hamiltonian,
            &partition.coefficients,
            partition.n_geminal,
            with_v2,
            &linalg,
        )
    };
    let solve = |partition: &GeminalPartition, ints: &MoIntegrals, initial: Option<&[Array2<f64>]>| {
        solve_reference(
            partition,
            ints,
            triplet_geminal,
            initial,
            options.max_iterations,
            options.energy_tolerance,
            options.coefficient_tolerance,
            &linalg,
        )
    };

    let mut ints = build(&partition)?;
    let mut reference = solve(&partition, &ints, None)?;
    if doubly_occupied(&partition).len() >= 2 {
        let fock_sum = &reference.fock[0] + &reference.fock[1];
        let dipoles = match options.occupied_orbitals {
            OccupiedOrbitalChoice::Boys => Some(ao_dipoles(molecule, uhf.basis_representation)?),
            OccupiedOrbitalChoice::PseudoCanonical => None,
        };
        rotate_doubly_occupied(&mut partition, options.occupied_orbitals, &fock_sum, dipoles.as_ref(), &linalg)?;
        ints = build(&partition)?;
        let initial: Vec<Array2<f64>> = reference.geminals.iter().map(|g| g.coefficients.clone()).collect();
        reference = solve(&partition, &ints, Some(&initial))?;
    }

    let mut pt2 = Pt2::new(&ints, &reference, partition.owner(), with_v2, &linalg)?;
    if options.frozen_core_pairs > 0 {
        let mut doubly: Vec<(f64, usize)> = reference
            .geminals
            .iter()
            .enumerate()
            .filter(|(_, g)| g.dimension() == 1)
            .map(|(mu, g)| {
                let i = g.orbitals[0];
                (reference.fock[0][(i, i)] + reference.fock[1][(i, i)], mu)
            })
            .collect();
        doubly.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        if doubly.len() < options.frozen_core_pairs {
            bail!("{} frozen core pairs requested but only {} doubly occupied geminals", options.frozen_core_pairs, doubly.len());
        }
        let frozen: Vec<usize> = doubly.iter().take(options.frozen_core_pairs).map(|&(_, mu)| mu).collect();
        pt2.freeze(&frozen);
    }
    let parts = pt2.evaluate(options.virtual_partitioning, options.report_both_partitionings);

    let nuclear = uhf.nuclear_repulsion_energy;
    let slg_energy = reference.energy + nuclear;
    let static_energy = slg_energy + parts.static_part;
    let base = static_energy + parts.one_virtual;
    let total_energy_v1 = parts.two_virtual_v1.map(|e| base + e);
    let total_energy_v2 = parts.two_virtual_v2.map(|e| base + e);
    let result = UnoslgptResult {
        uhf_energy: uhf.total_energy,
        uhf_spin_squared: uhf.spin_squared,
        nuclear_repulsion_energy: nuclear,
        slg_energy,
        slg_spin_squared: reference.spin_squared(),
        zero_order_energy: reference.zero_order_energy,
        static_energy,
        total_energy_v1,
        total_energy_v2,
        geminals: geminal_reports(&partition, &reference),
        split_pairs: partition.split_subspaces().len(),
        geminal_orbitals: partition.n_geminal,
        virtual_orbitals: partition.n_virtual(),
        slg_iterations: reference.iterations,
        triplet: options.triplet,
        second_order: parts,
        wall_seconds: started.elapsed().as_secs_f64(),
    };
    if options.verbosity > 0 {
        print_result(&result, options);
    }
    Ok(result)
}

fn integral_factors(molecule: &mut Molecule, uhf: &UhfResult, source: &UnoslgptIntegrals) -> Result<CholeskyFactors> {
    match source {
        UnoslgptIntegrals::Cholesky(threshold) => {
            if uhf.basis_representation != RhfBasisRepresentation::Spherical {
                bail!("UNOSLGPT2 Cholesky integrals need a spherical basis");
            }
            let options = RhfOptions {
                basis_representation: RhfBasisRepresentation::Spherical,
                eri_algorithm: RhfEriAlgorithm::HybridObaraSaika,
                ..RhfOptions::default()
            };
            crate::integrals::cholesky_eri::direct::cholesky_direct(molecule, &options, *threshold)
        }
        UnoslgptIntegrals::Ri(auxiliary) => {
            crate::integrals::cholesky_eri::from_ri::ri_factors(molecule, auxiliary, uhf.basis_representation)
        }
    }
}

fn ao_dipoles(molecule: &mut Molecule, representation: RhfBasisRepresentation) -> Result<[Array2<f64>; 3]> {
    let cartesian = molecule.build_dipole_matrices();
    match representation {
        RhfBasisRepresentation::Cartesian => Ok(cartesian),
        RhfBasisRepresentation::Spherical => {
            let basis = MolecularSphericalBasis::new(molecule);
            Ok([
                basis.transform_operator(&cartesian[0])?,
                basis.transform_operator(&cartesian[1])?,
                basis.transform_operator(&cartesian[2])?,
            ])
        }
    }
}

fn geminal_reports(partition: &GeminalPartition, reference: &SlgReference) -> Vec<GeminalReport> {
    reference
        .geminals
        .iter()
        .zip(&partition.overlaps)
        .map(|(g, &lambda)| {
            if g.dimension() == 1 {
                return GeminalReport {
                    occupations: vec![1.0 + lambda],
                    overlap: lambda,
                    gamma_degrees: 0.0,
                    delta_degrees: 0.0,
                    gamma_uhf_degrees: 0.0,
                    delta_uhf_degrees: 0.0,
                    open_singlet_weight: 0.0,
                    energy: g.energy,
                    triplet_root: false,
                };
            }
            let c = &g.coefficients;
            let sign = if c[(0, 0)] < 0.0 { -1.0 } else { 1.0 };
            let triplet = sign * (c[(0, 1)] - c[(1, 0)]) / std::f64::consts::SQRT_2;
            let delta = triplet.clamp(-1.0, 1.0).asin();
            let gamma = (-sign * c[(1, 1)]).atan2(sign * c[(0, 0)]);
            let alpha = 0.5 * lambda.clamp(-1.0, 1.0).acos();
            let delta_uhf = ((2.0 * alpha).sin() / std::f64::consts::SQRT_2).asin();
            let gamma_uhf = (alpha.cos().powi(2) / (alpha.cos().powi(4) + alpha.sin().powi(4)).sqrt()).acos();
            GeminalReport {
                occupations: vec![1.0 + lambda, 1.0 - lambda],
                overlap: lambda,
                gamma_degrees: gamma.to_degrees(),
                delta_degrees: delta.to_degrees(),
                gamma_uhf_degrees: gamma_uhf.to_degrees(),
                delta_uhf_degrees: delta_uhf.to_degrees(),
                open_singlet_weight: open_singlet_weight(c),
                energy: g.energy,
                triplet_root: super::reference::triplet_weight(c) >= 0.5,
            }
        })
        .collect()
}

fn print_result(r: &UnoslgptResult, options: &UnoslgptOptions) {
    println!();
    println!("UNOSLGPT2: geminal PT2 on UHF natural orbitals (Foldvari et al., JCP 150, 034103 (2019))");
    println!(
        "  State:                   {}",
        if r.triplet { "M_S = 0 triplet (triplet root in the most split geminal)" } else { "singlet" }
    );
    println!("  Split threshold:         {:.4} (weak UNO occupation)", options.split_threshold);
    println!(
        "  Subspaces:               {} geminals, {} split pairs, {} geminal orbitals, {} virtual",
        r.geminals.len(),
        r.split_pairs,
        r.geminal_orbitals,
        r.virtual_orbitals
    );
    println!(
        "  Doubly occupied orbitals: {}",
        match options.occupied_orbitals {
            OccupiedOrbitalChoice::PseudoCanonical => "pseudo-canonical",
            OccupiedOrbitalChoice::Boys => "Boys localized",
        }
    );
    println!("  Split pairs (UNO occupations; SLG gamma, delta and UHF values, degrees; open-shell singlet weight):");
    for g in r.geminals.iter().filter(|g| g.occupations.len() == 2) {
        println!(
            "    n = {:.5}/{:.5}  gamma {:7.2} (UHF {:7.2})  delta {:7.2} (UHF {:7.2})  w_os {:.2e}{}",
            g.occupations[0],
            g.occupations[1],
            g.gamma_degrees,
            g.gamma_uhf_degrees,
            g.delta_degrees,
            g.delta_uhf_degrees,
            g.open_singlet_weight,
            if g.triplet_root { "  [triplet root]" } else { "" }
        );
    }
    println!("  <S^2> UHF / SLG:         {:.6} / {:.6}", r.uhf_spin_squared, r.slg_spin_squared);
    println!("  E(UHF):                  {:.10} Eh", r.uhf_energy);
    println!("  E(UNOSLG):               {:.10} Eh  ({} iterations)", r.slg_energy, r.slg_iterations);
    let p = &r.second_order;
    println!("  E2 static (II-IV):       {:.10} Eh", p.static_part);
    println!("  E2 one electron in V:    {:.10} Eh", p.one_virtual);
    if let Some(v) = p.two_virtual_v1 {
        println!("  E2 two in V, V1:         {:.10} Eh", v);
    }
    if let Some(v) = p.two_virtual_v2 {
        println!("  E2 two in V, V2:         {:.10} Eh", v);
    }
    println!("  E(UNOSLGPT2, static):    {:.10} Eh", r.static_energy);
    if let Some(e) = r.total_energy_v1 {
        println!("  E(UNOSLGPT2, V1):        {:.10} Eh", e);
    }
    if let Some(e) = r.total_energy_v2 {
        println!("  E(UNOSLGPT2, V2):        {:.10} Eh", e);
    }
    println!("  Smallest |denominator|:  {:.3e} Eh", p.smallest_denominator);
    println!("  Wall time:               {:.2} s", r.wall_seconds);
}
