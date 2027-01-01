//! SC-NEVPT2 against PySCF 2.12.1 `mrpt.NEVPT`, class by class.
//!
//! The references are CASCI on tightly converged RHF orbitals (reproducible to
//! 1e-14 in PySCF). Behemoth's
//! RHF differs from PySCF's by ~1e-8 Eh, which bounds the agreement. The
//! Cholesky threshold is 1e-10, so the factorisation error is far below that.

use anyhow::Result;

use super::driver::sc_nevpt2;
use super::options::{DensityAlgorithm, FactorSource, NevptOptions};
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::casci_reference::casci_at_reference_orbitals;
use crate::correlation::casscf::CasscfOptions;
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions};
use crate::molecule::Molecule;

const WATER: &str = "3
H2O
O 0.000000 0.000000 0.000000
H 0.000000 0.757000 0.587000
H 0.000000 -0.757000 0.587000
";
const WATER_CCPVDZ: &str = "3
H2O
O 0.000000 0.000000 0.117300
H 0.000000 0.757200 -0.469200
H 0.000000 -0.757200 -0.469200
";
const FORMALDEHYDE: &str = "4
H2CO
C 0.000000 0.000000 0.000000
O 0.000000 0.000000 1.208000
H 0.000000 0.943000 -0.587000
H 0.000000 -0.943000 -0.587000
";

/// PySCF class order: Sr, Si, Sijrs, Sijr, Srsi, Srs, Sij, Sir.
fn check(
    label: &str,
    xyz: &str,
    basis: &str,
    spherical: bool,
    active: Vec<usize>,
    reference_cas: f64,
    reference: [f64; 8],
) -> Result<()> {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis(basis);
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions {
            verbosity: 0,
            basis_representation: if spherical { RhfBasisRepresentation::Spherical } else { RhfBasisRepresentation::Cartesian },
            ..RhfOptions::default()
        },
    )?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let casci = casci_at_reference_orbitals(
        &rhf,
        eris,
        &CasscfOptions {
            active_space: AbInitioCasciActiveSpace::new(active),
            ci,
            verbosity: 0,
            ..CasscfOptions::default()
        },
    )?;
    println!("  {label}: E_CAS {:.10} (PySCF {reference_cas:.10}, diff {:.1e})", casci.energy, casci.energy - reference_cas);
    // Both density algorithms must reproduce PySCF.
    for densities in [DensityAlgorithm::Full, DensityAlgorithm::Blocked] {
        let result = sc_nevpt2(
            &rhf,
            &casci,
            eris,
            &NevptOptions {
                factors: FactorSource::Cholesky { threshold: 1.0e-10 },
                densities,
                verbosity: 0,
                ..NevptOptions::default()
            },
        )?;
        println!("   densities {densities:?}:");
        let mut worst = 0.0_f64;
        for (class, expected) in result.classes.iter().zip(reference) {
            let diff = class.energy - expected;
            println!("    {:<6} {:<6} {:16.10}  PySCF {:16.10}  diff {:+.2e}", class.label, class.class, class.energy, expected, diff);
            worst = worst.max(diff.abs());
        }
        let total: f64 = reference.iter().sum();
        println!("    E2            {:16.10}  PySCF {:16.10}  diff {:+.2e}", result.correlation_energy, total, result.correlation_energy - total);
        assert!(worst < 5.0e-8, "{label} ({densities:?}): a class differs from PySCF by {worst:.2e}");
    }
    Ok(())
}

#[test]
fn sc_nevpt2_matches_pyscf_on_water_cas_4_3() -> Result<()> {
    check(
        "water CAS(4,3)/STO-3G",
        WATER,
        "sto-3g",
        false,
        vec![3, 4, 5],
        -74.967466392032,
        [0.0, -0.0038679061, -0.0095573945, -0.0054239414, -0.0001873519, -0.0014214337, -0.0034463775, -0.0094934155],
    )
}

#[test]
fn sc_nevpt2_matches_pyscf_on_water_cas_4_4() -> Result<()> {
    check(
        "water CAS(4,4)/STO-3G",
        WATER,
        "sto-3g",
        false,
        vec![3, 4, 5, 6],
        -74.970503074298,
        [0.0, -0.0136925171, 0.0, 0.0, 0.0, 0.0, -0.0151582655, 0.0],
    )
}

#[test]
fn sc_nevpt2_matches_pyscf_on_formaldehyde() -> Result<()> {
    check(
        "H2CO CAS(4,3)/6-31G",
        FORMALDEHYDE,
        "6-31g",
        false,
        vec![6, 7, 8],
        -113.835207847254,
        [-0.0160953554, -0.0000067111, -0.0665915823, -0.0011590345, -0.0607883831, -0.0155931934, -0.0013236719, -0.0292198655],
    )
}

/// All eight classes non-zero.
#[test]
fn sc_nevpt2_matches_pyscf_on_water_cc_pvdz() -> Result<()> {
    check(
        "water CAS(4,4)/cc-pVDZ",
        WATER_CCPVDZ,
        "cc-pvdz",
        true,
        vec![3, 4, 5, 6],
        -76.027319021924,
        [
            -0.00382774110973,
            -0.00162111872228,
            -0.03368972940883,
            -0.01104656186617,
            -0.07027659527214,
            -0.05139809089091,
            -0.00281920854765,
            -0.02286695302207,
        ],
    )
}

/// The determinant-blocked builder reproduces the full one element by element,
/// on an arbitrary (not eigen-) vector, for equal and unequal spin counts.
#[test]
fn blocked_density_products_match_the_full_build() -> Result<()> {
    use super::active_products::ActiveTensors;
    use crate::correlation::casscf::strings::ExcitationTable;
    for (n, n_alpha, n_beta) in [(6, 3, 3), (6, 4, 2)] {
        let n_det = ExcitationTable::build(n, n_alpha)?.len() * ExcitationTable::build(n, n_beta)?.len();
        // Deterministic, dense, normalised.
        let mut psi: Vec<f64> = (0..n_det).map(|i| ((i as f64 * 0.7318).sin() + 0.1 * (i as f64 * 1.913).cos())).collect();
        let norm = psi.iter().map(|x| x * x).sum::<f64>().sqrt();
        psi.iter_mut().for_each(|x| *x /= norm);
        let full = ActiveTensors::build(&psi, n, n_alpha, n_beta, 4000, false)?;
        let blocked = ActiveTensors::build(&psi, n, n_alpha, n_beta, 4000, true)?;
        let largest = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
        let (d1, d2, d3, dg3) = (
            largest(&full.gamma, &blocked.gamma),
            largest(&full.t2, &blocked.t2),
            largest(&full.t3, &blocked.t3),
            largest(&full.gam3, &blocked.gam3),
        );
        println!("  CAS({n},{n_alpha}a{n_beta}b): max |d gamma| {d1:.2e}, |d t2| {d2:.2e}, |d t3| {d3:.2e}, |d gam3| {dg3:.2e}");
        assert!(d1.max(d2).max(d3).max(dg3) < 1.0e-12);
    }
    Ok(())
}
