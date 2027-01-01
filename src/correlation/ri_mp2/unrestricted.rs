//! Correlation-only RI-UMP2 on canonical UHF orbitals. Build the two
//! whitened (ia|Q) blocks once, then stream occupied pairs. This path is
//! independent of the stationary derivative implementation and never
//! forms the four-index AO or MO tensor.
//!
//! The fit and pair decomposition use Hättig, Hellweg & Köhn, Phys. Chem.
//! Chem. Phys. 8, 1159 (2006), doi:10.1039/B515355G, Eqs. 1–4. For the
//! independent spin sums see Aikens & Gordon, J. Phys. Chem. A 108, 3103
//! (2004), doi:10.1021/jp031142t. The reference Fock matrix is conventional.

use super::{factors::build_active_ov_factors, metric::CoulombMetricFactor};
use crate::correlation::ump2::{validate_occupations, UmpOptions, UmpResult};
use crate::hamiltonian::hartree_fock::{
    hessian::check_open_geometry, scf::uhf::open_shell_occupations, HartreeFockTwoElectronMode,
    UhfResult,
};
use crate::integrals::{
    ri_auxiliary_basis::RiAuxiliaryBasis, ri_three_center::build_ri_coulomb_integrals,
};
use crate::molecule::Molecule;
use crate::numeric::{
    blas_threads::SingleThreadedBlas,
    linalg::{Backend, LinAlg},
    memory::MemoryBudget,
};
use anyhow::{ensure, Result};
use ndarray::{s, Array2};
use rayon::prelude::*;
use std::time::Instant;

/// Energies in hartree, with the dimensions of the actual correlation
/// fit. Both spin sectors use one metric, cutoff and auxiliary basis.
#[derive(Clone, Debug)]
pub struct RiUmp2Result {
    pub ump2: UmpResult,
    pub auxiliary_basis: String,
    pub auxiliary_functions: usize,
    pub metric_rank: usize,
}

/// Whitened rows are ordered by active occupied then virtual index. The
/// gap is in hartree and excludes frozen orbitals only in its occupied leg.
struct Sector<'a> {
    occ: usize,
    frozen: usize,
    nv: usize,
    eps: &'a [f64],
    b: Array2<f64>,
}

/// Return the ordered same-spin sum with factor 1/4 or the cross-spin
/// Coulomb sum with unit prefactor. The denominator is stored positive,
/// hence both contributions carry a minus sign. Reduce in pair order
/// to make the floating-point sum independent of thread scheduling.
fn pair_energy(a: &Sector, b: &Sector, same: bool, tol: f64) -> Result<(f64, f64)> {
    let nj = b.occ - b.frozen;
    let pairs = (0..(a.occ - a.frozen) * nj)
        .into_par_iter()
        .map(|ij| -> Result<(f64, f64)> {
            let (i, j) = (ij / nj, ij % nj);
            let ia = a.b.slice(s![i * a.nv..(i + 1) * a.nv, ..]);
            let jb = b.b.slice(s![j * b.nv..(j + 1) * b.nv, ..]);
            let g = LinAlg::new(Backend::Auto)?.matmul_views(ia, jb.t());
            let eij = a.eps[a.frozen + i] + b.eps[b.frozen + j];
            let (mut pair, mut min) = (0., f64::INFINITY);
            for ((u, v), &integral) in g.indexed_iter() {
                let d = a.eps[a.occ + u] + b.eps[b.occ + v] - eij;
                ensure!(
                    d.is_finite() && d > tol,
                    "RI-UMP2 denominator at occupied pair ({}, {}) is {d:.3e} Eh",
                    i + 1 + a.frozen,
                    j + 1 + b.frozen
                );
                min = min.min(d);
                let numerator = if same {
                    0.25 * (integral - g[(v, u)]).powi(2)
                } else {
                    integral * integral
                };
                pair -= numerator / d;
            }
            Ok((pair, min))
        })
        .collect::<Vec<_>>();
    let (mut sum, mut smallest) = (0., f64::INFINITY);
    for term in pairs {
        let (v, d) = term?;
        sum += v;
        smallest = smallest.min(d);
    }
    ensure!(sum.is_finite(), "non-finite RI-UMP2 pair sum");
    Ok((sum, smallest))
}

/// Evaluate unscaled opposite- and same-spin pair energies in a UKS
/// double hybrid using the RI-UMP2 spin contraction. Each spin supplies
/// its number of occupied orbitals, canonical energies (Eh) and whitened
/// OV rows ordered by active hole then particle. Exclude paired cores
/// equally in both spins. A single electron has no doubles denominator.
#[cfg(feature = "libxc")]
pub(crate) fn spin_components(
    channels: [(usize, &[f64], Array2<f64>); 2],
    frozen: usize,
    tolerance: f64,
) -> Result<(f64, f64, f64)> {
    let [a, b] = channels.map(|(occ, eps, b)| Sector {
        occ,
        frozen,
        nv: eps.len().saturating_sub(occ),
        eps,
        b,
    });
    ensure!(
        a.b.ncols() == b.b.ncols() && tolerance.is_finite() && tolerance > 0.,
        "invalid spin-resolved PT2 metric or tolerance"
    );
    for s in [&a, &b] {
        ensure!(
            frozen <= s.occ && s.occ <= s.eps.len() && s.b.nrows() == (s.occ - frozen) * s.nv,
            "invalid spin-resolved RI-PT2 factor dimensions"
        );
        if s.occ > frozen {
            ensure!(
                s.nv > 0 && s.eps[s.occ] - s.eps[s.occ - 1] > tolerance,
                "UKS RI-PT2 needs a positive occupied-virtual gap"
            );
        }
    }
    let _guard = SingleThreadedBlas::acquire();
    let same = |s: &Sector| {
        if s.occ - frozen >= 2 {
            pair_energy(s, s, true, tolerance)
        } else {
            Ok((0., f64::INFINITY))
        }
    };
    let (aa, daa) = same(&a)?;
    let (bb, dbb) = same(&b)?;
    let (ab, dab) = pair_energy(&a, &b, false, tolerance)?;
    Ok((ab, aa + bb, daa.min(dbb).min(dab)))
}

/// Evaluate RI-UMP2 at a converged UHF geometry. Inputs specify the
/// fitting basis, separate frozen counts and the in-core budget in MiB.
/// The reference orbital and fit representation (Cartesian or spherical)
/// must coincide. Time spent in UHF is excluded from wall_time_seconds.
pub fn unrestricted_ri_mp2(
    mol: &Molecule,
    hf: &UhfResult,
    o: &UmpOptions,
    aux_name: &str,
) -> Result<RiUmp2Result> {
    validate_occupations(hf, o)?;
    ensure!(
        matches!(hf.two_electron_mode, HartreeFockTwoElectronMode::Exact),
        "RI-UMP2 needs a conventional UHF reference"
    );
    // The fit is rebuilt at the current geometry. Never combine it with
    // orbitals belonging to a different charge, spin, basis or geometry.
    ensure!(
        open_shell_occupations(mol.electron_count()?, mol.multi)?
            == (hf.alpha_electrons, hf.beta_electrons),
        "RI-UMP2 UHF occupations disagree with the molecular charge or multiplicity"
    );
    ensure!(
        !aux_name.trim().is_empty(),
        "RI-UMP2 needs a correlation-fitting basis"
    );
    let start = Instant::now();
    let aux = RiAuxiliaryBasis::load_correlation(mol, aux_name, hf.basis_representation)?;
    let nao = hf.alpha_molecular_orbitals.nrows() as u128;
    let n = hf
        .alpha_molecular_orbitals
        .ncols()
        .max(hf.beta_molecular_orbitals.ncols()) as u128;
    let occ = hf.alpha_electrons.max(hf.beta_electrons) as u128;
    let m = aux.number_of_functions() as u128;
    let budget = MemoryBudget::from_megabytes(o.max_memory_mb)?;
    // Include both whitened factors, transformation workspace, the
    // packed triples, the metric diagonalization, HF arrays and one
    // virtual-pair panel per Rayon worker, all in f64 elements.
    let bytes = 8
        * (nao * (nao + 1) / 2 * m
            + 12 * m * m
            + (6 * occ + 2) * nao * m
            + (16 + rayon::current_num_threads() as u128) * n * n
            + 2 * occ * occ);
    ensure!(
        bytes <= budget.max_bytes() as u128,
        "RI-UMP2 integral and pair panels need {:.1} MiB, exceeding max_memory_mb={}",
        bytes as f64 / 1048576.,
        o.max_memory_mb
    );
    check_open_geometry(
        &mut mol.clone(),
        hf.basis_representation,
        &hf.overlap,
        &hf.core_hamiltonian,
    )?;
    let ints = build_ri_coulomb_integrals(mol, &aux, hf.basis_representation)?;
    let metric = CoulombMetricFactor::factor(&ints.metric)?;
    let factors = |c: &Array2<f64>, occ: usize, frozen: usize| -> Result<Array2<f64>> {
        Ok(build_active_ov_factors(
            &ints.three_center,
            c,
            &(frozen..occ).collect::<Vec<_>>(),
            &(occ..c.ncols()).collect::<Vec<_>>(),
            &metric,
            o.max_memory_mb,
        )?
        .whitened)
    };
    let a = Sector {
        occ: hf.alpha_electrons,
        frozen: o.frozen_alpha_occupied_orbitals,
        nv: hf.alpha_molecular_orbitals.ncols() - hf.alpha_electrons,
        eps: &hf.alpha_orbital_energies,
        b: factors(
            &hf.alpha_molecular_orbitals,
            hf.alpha_electrons,
            o.frozen_alpha_occupied_orbitals,
        )?,
    };
    let b = Sector {
        occ: hf.beta_electrons,
        frozen: o.frozen_beta_occupied_orbitals,
        nv: hf.beta_molecular_orbitals.ncols() - hf.beta_electrons,
        eps: &hf.beta_orbital_energies,
        b: factors(
            &hf.beta_molecular_orbitals,
            hf.beta_electrons,
            o.frozen_beta_occupied_orbitals,
        )?,
    };
    drop(ints);
    let integral_transformation_seconds = start.elapsed().as_secs_f64();
    let eval = Instant::now();
    // Distribute occupied pairs with Rayon and keep each virtual
    // matrix product single-threaded inside this parallel region.
    let _guard = SingleThreadedBlas::acquire();
    let (aa, daa) = pair_energy(&a, &a, true, o.denominator_tolerance)?;
    let (bb, dbb) = pair_energy(&b, &b, true, o.denominator_tolerance)?;
    let (ab, dab) = pair_energy(&a, &b, false, o.denominator_tolerance)?;
    let ec = aa + bb + ab;
    let ump2 = UmpResult {
        reference_energy: hf.total_energy,
        alpha_alpha_correlation_energy: aa,
        beta_beta_correlation_energy: bb,
        alpha_beta_correlation_energy: ab,
        correlation_energy: ec,
        total_energy: hf.total_energy + ec,
        frozen_alpha_occupied_orbitals: a.frozen,
        frozen_beta_occupied_orbitals: b.frozen,
        correlated_alpha_occupied_orbitals: a.occ - a.frozen,
        correlated_beta_occupied_orbitals: b.occ - b.frozen,
        alpha_virtual_orbitals: a.nv,
        beta_virtual_orbitals: b.nv,
        smallest_denominator: daa.min(dbb).min(dab),
        integral_transformation_seconds,
        energy_evaluation_seconds: eval.elapsed().as_secs_f64(),
        wall_time_seconds: start.elapsed().as_secs_f64(),
    };
    if o.verbosity > 0 {
        println!(
            "RI-UMP2 correlation fit {} ({} functions, rank {})",
            aux.name(),
            m,
            metric.rank()
        );
        println!(
            "  UHF reference energy            {:>20.12} Hartree",
            hf.total_energy
        );
        println!("  Alpha-alpha correlation         {aa:>20.12} Hartree");
        println!("  Beta-beta correlation           {bb:>20.12} Hartree");
        println!("  Alpha-beta correlation          {ab:>20.12} Hartree");
        println!("  RI-UMP2 correlation energy      {ec:>20.12} Hartree");
        println!(
            "  RI-UMP2 total energy            {:>20.12} Hartree",
            ump2.total_energy
        );
    }
    Ok(RiUmp2Result {
        ump2,
        auxiliary_basis: aux.name().into(),
        auxiliary_functions: aux.number_of_functions(),
        metric_rank: metric.rank(),
    })
}
