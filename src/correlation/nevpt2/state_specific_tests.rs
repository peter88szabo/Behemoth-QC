//! SC-NEVPT2 on several roots of a state average, against PySCF 2.12.1.
//!
//! Reference calculation: a three-root singlet CASCI on tightly converged RHF
//! orbitals, spherical cc-pVDZ. `state_specific` is `NEVPT(mc, root=i)`, which
//! canonicalises the inactive and virtual blocks with root i's own density --
//! the PySCF and OpenMolcas (Angeli) convention. `state_averaged` canonicalises
//! once with the equal-weight average density. Behemoth's RHF differs from
//! PySCF's by ~1e-8 Eh, which bounds the agreement; the Cholesky threshold is
//! 1e-10, far below it.

use anyhow::Result;

use super::driver::sc_nevpt2_with_factors;
use super::options::{NevptOptions, OrbitalEnergyReference};
use super::state_specific::sc_nevpt2_roots;
use crate::correlation::casci::AbInitioCasciActiveSpace;
use crate::correlation::casscf::casci_reference::casci_at_reference_orbitals;
use crate::correlation::casscf::{CasscfOptions, CasscfResult, SpinPenalty};
use crate::correlation::xtb_correlation_methods::casci::CasciOptions;
use crate::hamiltonian::hartree_fock::{restricted_hartree_fock, RhfBasisRepresentation, RhfOptions, RhfResult};
use crate::integrals::cholesky_eri::two_step::cholesky_two_step;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::molecule::Molecule;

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
type Classes = [f64; 8];

/// A singlet CASCI with `n_roots` equally weighted roots on spherical cc-pVDZ
/// RHF orbitals, and its Cholesky vectors at tau = 1e-10.
fn casci(xyz: &str, active: Vec<usize>, n_roots: usize) -> Result<(RhfResult, CasscfResult, CholeskyFactors)> {
    let mut molecule = Molecule::new(xyz).charge(0).multi(1).basis("cc-pvdz");
    let rhf = restricted_hartree_fock(
        &mut molecule,
        &RhfOptions { verbosity: 0, basis_representation: RhfBasisRepresentation::Spherical, ..RhfOptions::default() },
    )?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let mut ci = CasciOptions { build_dense_hamiltonian: false, ..CasciOptions::default() };
    ci.davidson.tolerance = 1.0e-10;
    let reference = casci_at_reference_orbitals(
        &rhf,
        eris,
        &CasscfOptions {
            active_space: AbInitioCasciActiveSpace::new(active),
            ci,
            state_weights: vec![1.0 / n_roots as f64; n_roots],
            spin_penalty: Some(SpinPenalty::default()),
            verbosity: 0,
            ..CasscfOptions::default()
        },
    )?;
    let cholesky = cholesky_two_step(eris, 1.0e-10)?;
    Ok((rhf, reference, cholesky))
}

fn options(roots: usize, orbital_energies: OrbitalEnergyReference) -> NevptOptions {
    NevptOptions { roots, orbital_energies, verbosity: 0, ..NevptOptions::default() }
}

/// Every class of every root within `tolerance` of PySCF.
fn check(label: &str, case: &(RhfResult, CasscfResult, CholeskyFactors), variant: OrbitalEnergyReference, cas: &[f64], reference: &[Classes]) -> Result<()> {
    let (rhf, casci, cholesky) = case;
    let results = sc_nevpt2_roots(rhf, casci, cholesky, &options(reference.len(), variant))?;
    assert_eq!(results.len(), reference.len(), "{label}: one result per requested root");
    let mut worst = 0.0_f64;
    println!("  {label} ({variant:?}):");
    for ((result, expected), e_cas) in results.iter().zip(reference).zip(cas) {
        println!(
            "   root {}: E_CAS {:.10} (PySCF {e_cas:.10}, diff {:+.1e})",
            result.root,
            result.reference_energy,
            result.reference_energy - e_cas
        );
        for (class, value) in result.classes.iter().zip(expected) {
            let diff = class.energy - value;
            println!("     {:<6} {:<6} {:16.10}  PySCF {:16.10}  diff {:+.2e}", class.label, class.class, class.energy, value, diff);
            worst = worst.max(diff.abs());
        }
        let total: f64 = expected.iter().sum();
        println!("     E2            {:16.10}  PySCF {:16.10}  diff {:+.2e}", result.correlation_energy, total, result.correlation_energy - total);
    }
    assert!(worst < 5.0e-8, "{label} ({variant:?}): a class differs from PySCF by {worst:.2e}");
    Ok(())
}

const WATER_CAS: [f64; 3] = [-76.027319021924, -75.676221454907, -75.600856280794];
const FORMALDEHYDE_CAS: [f64; 3] = [-113.897679409096, -113.705484167024, -113.457462580664];

#[test]
fn state_specific_nevpt2_matches_pyscf_for_every_root_of_water() -> Result<()> {
    let case = casci(WATER_CCPVDZ, vec![3, 4, 5, 6], 3)?;
    check(
        "water CAS(4,4)/cc-pVDZ",
        &case,
        OrbitalEnergyReference::StateSpecific,
        &WATER_CAS,
        &[
            [-0.003827739713, -0.001621117440, -0.033689729437, -0.011046561973, -0.070276595713, -0.051398091721, -0.002819208807, -0.022866952559],
            [-0.053473598627, -0.021966863012, -0.033249358504, -0.011982737058, -0.057709592655, -0.031510411239, -0.001615786745, -0.052018369210],
            [-0.056963794251, -0.018625853262, -0.033207432758, -0.010921205658, -0.057531043393, -0.032135837275, -0.000992559257, -0.052336491094],
        ],
    )?;
    check(
        "water CAS(4,4)/cc-pVDZ",
        &case,
        OrbitalEnergyReference::StateAveraged,
        &WATER_CAS,
        &[
            [-0.004083041193, -0.001447311084, -0.033369605637, -0.010418587107, -0.072977977310, -0.055556792164, -0.002468960090, -0.022779944580],
            [-0.051080914156, -0.023418417252, -0.033369605637, -0.012271350475, -0.056701146180, -0.030391856631, -0.001715277620, -0.052172161212],
            [-0.053844965076, -0.020060987308, -0.033369605637, -0.011235356810, -0.056469194843, -0.030872160939, -0.001059516957, -0.052580241520],
        ],
    )
}

#[test]
fn state_specific_nevpt2_matches_pyscf_for_every_root_of_formaldehyde() -> Result<()> {
    let case = casci(FORMALDEHYDE, vec![6, 7, 8], 3)?;
    check(
        "H2CO CAS(4,3)/cc-pVDZ",
        &case,
        OrbitalEnergyReference::StateSpecific,
        &FORMALDEHYDE_CAS,
        &[
            [-0.018320612765, -0.000020627101, -0.101168757125, -0.007825774047, -0.105075066480, -0.029816580317, -0.001309543637, -0.035460066133],
            [-0.016633743596, -0.014251386861, -0.101717684962, -0.025769451500, -0.101593714661, -0.026381837247, 0.0, -0.052289914982],
            [-0.027825709632, -0.000170818678, -0.101486290088, -0.009029319732, -0.108599628401, -0.039813595171, -0.002995285049, -0.067038963825],
        ],
    )?;
    check(
        "H2CO CAS(4,3)/cc-pVDZ",
        &case,
        OrbitalEnergyReference::StateAveraged,
        &FORMALDEHYDE_CAS,
        &[
            [-0.018410843441, -0.000020604144, -0.101448112268, -0.007828139517, -0.105398492104, -0.029883378794, -0.001304398120, -0.035504836449],
            [-0.016623655739, -0.013839488779, -0.101448112268, -0.025574210681, -0.101319978187, -0.026245504034, 0.0, -0.051900629613],
            [-0.027743495203, -0.000178527271, -0.101448112268, -0.009050912848, -0.108726882434, -0.039946945381, -0.003014637344, -0.066784033014],
        ],
    )
}

/// A state average larger than the roots wanted: only the lowest `roots` are
/// corrected, in energy order, and asking for more than exist is refused.
#[test]
fn only_the_requested_lowest_roots_are_corrected() -> Result<()> {
    let (rhf, casci, cholesky) = casci(WATER_CCPVDZ, vec![3, 4, 5, 6], 3)?;
    let two = sc_nevpt2_roots(&rhf, &casci, &cholesky, &options(2, OrbitalEnergyReference::StateSpecific))?;
    assert_eq!(two.iter().map(|r| r.root).collect::<Vec<_>>(), vec![0, 1]);
    let too_many = sc_nevpt2_roots(&rhf, &casci, &cholesky, &options(4, OrbitalEnergyReference::StateSpecific));
    assert!(too_many.is_err(), "4 roots of a 3-state average must be refused");
    Ok(())
}

/// One state: the per-root path (Fock from the Cholesky vectors,
/// re-canonicalised) reproduces the single-state driver (Fock from the exact
/// integrals, CASSCF's canonical orbitals) to the Cholesky threshold.
#[test]
fn one_root_reproduces_the_single_state_driver() -> Result<()> {
    let (rhf, casci, cholesky) = casci(WATER_CCPVDZ, vec![3, 4, 5, 6], 1)?;
    let eris = rhf.packed_ao_electron_repulsion_integrals.as_ref().unwrap();
    let single = sc_nevpt2_with_factors(&rhf, &casci, eris, &cholesky, &NevptOptions { verbosity: 0, ..NevptOptions::default() })?;
    let roots = sc_nevpt2_roots(&rhf, &casci, &cholesky, &options(1, OrbitalEnergyReference::StateSpecific))?;
    let diff = roots[0].correlation_energy - single.correlation_energy;
    println!("  single-state driver {:.12}  per-root path {:.12}  diff {diff:+.2e}", single.correlation_energy, roots[0].correlation_energy);
    assert!(diff.abs() < 1.0e-9, "one root differs from the single-state driver by {diff:.2e}");
    Ok(())
}
