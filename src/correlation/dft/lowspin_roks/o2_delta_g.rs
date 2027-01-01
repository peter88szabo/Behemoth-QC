//! First physical validation case: the O2 X^3(Sigma_g^-) -> a^1(Delta_g) gap.
//!
//! Molecular oxygen's ground state has two electrons in the degenerate
//! pi_g^* orbitals, coupled as the triplet a single UKS calculation already
//! reaches directly. Its lowest excited state, a^1(Delta_g), is exactly the
//! textbook two-open-orbital singlet this module targets: same two pi_g^*
//! spatial orbitals, same closed core, only the spin coupling differs. That
//! makes O2 close to an ideal first physical test: no orbital promotion is
//! needed to build the initial guess (the triplet's own converged alpha
//! orbitals already have the right closed/open partition), and the singlet is
//! a genuinely two-orbital state rather than an approximation to one.
//!
//! Real experimental gap: 0.98 eV (7918 cm^-1). Approximate density
//! functionals in a small basis are not expected to reproduce that number
//! closely -- the implementation notes are explicit that "the papers
//! themselves document significant basis and functional sensitivity" -- so
//! these tests check that SGM converges to a state that is a genuine, nearby,
//! higher-energy singlet (not a collapse onto the triplet, and not a wild
//! excursion to an unrelated state), rather than asserting a tight literature
//! number. Two functionals are run -- PBE (pure GGA, 0% exact exchange) and
//! PBE0 (global hybrid, 25% exact exchange) -- since the hybrid exercises the
//! exact-exchange path through both the UKS reference build and every ROKS
//! microstate build, which the pure-GGA case does not touch at all.

use anyhow::Result;
use ndarray::{Array2, Axis};

use crate::correlation::dft::functionals::{GgaFunctional, LibxcAssembledGga, LibxcHybridGga};
use crate::correlation::dft::rks::{DftTwoElectronMode, RksOptions};
use crate::correlation::dft::uks::{unrestricted_kohn_sham_gga, unrestricted_kohn_sham_hybrid_gga};
use crate::correlation::dft::PreparedGgaXcIntegrator;
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

use super::context::RoksContext;
use super::evaluator::{nonredundant_pairs, rotation_from_step};
use super::sgm::{minimize_square_gradient, SgmOptions};
use super::spec::RoksStateSpec;

/// Experimental O-O bond length in the ground state, angstrom (NIST).
const O2_BOND_LENGTH_ANGSTROM: f64 = 1.2075;
pub(super) const HARTREE_TO_EV: f64 = 27.211386245988;

fn o2_geometry() -> String {
    format!(
        "2
O2
O 0.0 0.0 0.0
O 0.0 0.0 {O2_BOND_LENGTH_ANGSTROM}
"
    )
}

pub(super) fn o2_molecule(charge: isize, multiplicity: usize) -> Molecule {
    Molecule::new(&o2_geometry())
        .charge(charge)
        .multi(multiplicity)
        .basis("def2-svp")
}

pub(super) fn roks_options() -> RksOptions {
    RksOptions {
        two_electron_mode: DftTwoElectronMode::Exact,
        verbosity: 0,
        ..RksOptions::default()
    }
}

/// Everything about the O2 singlet problem that does not depend on which
/// solver is used to converge it: the converged triplet reference (for the
/// excitation-gap comparison), the ROKS context, the two-orbital singlet
/// spec, and the physically motivated initial guess (the triplet's own alpha
/// orbitals, which already carry the right closed/open partition).
///
/// Shared between solver-specific O2 tests ([`super::o2_delta_g`] for SGM,
/// [`super::o2_delta_g_gfdiis`] for GFDIIS) so that both solvers are tested
/// against the *identical* problem instance, making agreement between them a
/// real cross-validation rather than a coincidence of separately-built setups.
pub(super) struct O2SingletProblem<'a> {
    pub(super) context: RoksContext<'a>,
    pub(super) spec: RoksStateSpec,
    pub(super) initial_orbitals: Array2<f64>,
    pub(super) triplet_total_energy: f64,
    pub(super) closed: usize,
}

pub(super) fn build_o2_singlet_problem<'a, F, B>(
    label: &str,
    exact_exchange_fraction: f64,
    build_functional: B,
    roks_molecule: &'a mut Molecule,
) -> O2SingletProblem<'a>
where
    F: GgaFunctional + 'static,
    B: Fn() -> F,
{
    // Step 1: converge the actual ground state, UKS triplet 3(Sigma_g^-).
    // O2 has 16 electrons; the triplet has 9 alpha and 7 beta, so alpha
    // orbitals 0..6 are the closed core/bonding shells (also occupied in
    // beta) and alpha orbitals 7,8 are the singly occupied pi_g^* pair.
    let mut triplet_molecule = o2_molecule(0, 3);
    triplet_molecule.flatten_atom_orbital_info_for_hamiltonian();
    let triplet = if exact_exchange_fraction > 0.0 {
        unrestricted_kohn_sham_hybrid_gga(
            &mut triplet_molecule,
            &roks_options(),
            build_functional(),
            label,
            exact_exchange_fraction,
        )
    } else {
        unrestricted_kohn_sham_gga(
            &mut triplet_molecule,
            &roks_options(),
            build_functional(),
            label,
        )
    }
    .unwrap_or_else(|error| panic!("UKS triplet ground state must converge ({label}): {error}"));
    assert!(
        triplet.converged,
        "UKS 3(Sigma_g^-) reference did not converge ({label})"
    );
    assert_eq!(triplet.alpha_electrons, 9);
    assert_eq!(triplet.beta_electrons, 7);

    let closed = triplet.beta_electrons; // 7 doubly occupied shells.
    let open = triplet.alpha_electrons - triplet.beta_electrons; // 2.
    assert_eq!(
        open, 2,
        "O2's ground state must have exactly two unpaired electrons ({label})"
    );

    // Step 2: the two-open-orbital singlet spec, and the triplet's own alpha
    // orbitals as the initial common-orbital guess -- physically motivated,
    // since those orbitals already have the closed/open partition this
    // singlet needs, with no promotion or transition-orbital guess required.
    let spec = RoksStateSpec::two_orbital_singlet(closed).unwrap();
    let initial_orbitals = triplet.alpha_molecular_orbitals.clone();
    assert!(
        initial_orbitals.len_of(Axis(1)) > closed + open,
        "def2-SVP must supply at least one virtual orbital beyond the occupied \
         closed+open space ({label}): closed={closed}, open={open}, total={}",
        initial_orbitals.len_of(Axis(1))
    );

    // Step 3: a fresh ROKS context for the same geometry/functional/basis.
    roks_molecule.flatten_atom_orbital_info_for_hamiltonian();
    let context = RoksContext::new(
        roks_molecule,
        &roks_options(),
        exact_exchange_fraction,
        |molecule, grid, memory_mb| {
            Ok(Box::new(PreparedGgaXcIntegrator::new(
                molecule,
                RhfBasisRepresentation::Spherical,
                grid,
                build_functional(),
                memory_mb,
            )?))
        },
    )
    .unwrap_or_else(|error| panic!("ROKS context setup must succeed ({label}): {error}"));

    let initial_evaluation = context
        .evaluate(&initial_orbitals, &spec)
        .unwrap_or_else(|error| panic!("initial ROKS evaluation must succeed ({label}): {error}"));
    println!(
        "[{label}] O2 singlet initial guess: E={:.8} Eh, max|g|={:.3e}",
        initial_evaluation.energy,
        initial_evaluation.max_abs_gradient()
    );

    O2SingletProblem {
        context,
        spec,
        initial_orbitals,
        triplet_total_energy: triplet.total_energy,
        closed,
    }
}

/// Runs the full O2 3(Sigma_g^-) -> 1(Delta_g) validation for one functional.
///
/// `exact_exchange_fraction` must be `0.0` for a pure GGA and match the
/// hybrid's own fraction otherwise; `build_functional` constructs a fresh
/// [`GgaFunctional`] for each closure invocation (the UKS reference build and
/// the ROKS context's own integrator each need their own instance).
fn run_case<F, B>(label: &str, exact_exchange_fraction: f64, build_functional: B)
where
    F: GgaFunctional + 'static,
    B: Fn() -> F,
{
    let mut roks_molecule = o2_molecule(0, 1);
    let O2SingletProblem {
        context,
        spec,
        initial_orbitals,
        triplet_total_energy,
        closed,
    } = build_o2_singlet_problem(
        label,
        exact_exchange_fraction,
        build_functional,
        &mut roks_molecule,
    );

    // Step 4: converge the singlet with SGM.
    let options = SgmOptions {
        max_iterations: 200,
        gradient_tolerance: 5.0e-5,
        square_gradient_tolerance: 5.0e-8,
        ..SgmOptions::default()
    };
    let solution = minimize_square_gradient(initial_orbitals, &spec, &options, |orbitals| {
        context.evaluate(orbitals, &spec)
    })
    .unwrap_or_else(|error| panic!("SGM must run without error ({label}): {error}"));

    for (index, iteration) in solution.history.iter().enumerate() {
        if index % 10 == 0 || index + 1 == solution.history.len() {
            println!(
                "[{label}]   it {:3}  E={:14.8}  max|g|={:.3e}  Delta={:.3e}",
                iteration.iteration,
                iteration.energy,
                iteration.max_abs_gradient,
                iteration.square_gradient
            );
        }
    }

    assert!(
        solution.converged,
        "SGM did not converge for O2 1(Delta_g) ({label}): max|g|={:.3e} Delta={:.3e} after {} iterations",
        solution.evaluation.max_abs_gradient(),
        solution.evaluation.square_gradient(),
        solution.iterations
    );

    // The optimized orbitals must remain orthonormal.
    let overlap = context.overlap();
    let product = solution.orbitals.t().dot(overlap).dot(&solution.orbitals);
    let orthonormality_error = (&product - &Array2::<f64>::eye(product.len_of(Axis(0))))
        .iter()
        .map(|value| value.abs())
        .fold(0.0, f64::max);
    assert!(
        orthonormality_error < 1.0e-6,
        "ROKS orbitals drifted from AO-metric orthonormality ({label}): {orthonormality_error:.3e}"
    );

    let gap_hartree = solution.evaluation.energy - triplet_total_energy;
    let gap_ev = gap_hartree * HARTREE_TO_EV;
    println!(
        "[{label}] O2 3(Sigma_g^-) -> 1(Delta_g):  E_triplet={:.8}  E_singlet={:.8}  \
         gap={:.4} eV (experiment: 0.98 eV)",
        triplet_total_energy, solution.evaluation.energy, gap_ev
    );

    // The singlet must be genuinely above the triplet -- collapsing onto (or
    // below) the ground state would mean SGM found the wrong root -- and the
    // gap must be a physically plausible excitation energy, not a numerical
    // artifact. Neither functional is expected to hit 0.98 eV on the nose
    // (the implementation notes flag significant functional/basis
    // sensitivity for exactly this quantity), so the window is deliberately
    // generous.
    assert!(
        gap_ev > 0.05 && gap_ev < 3.0,
        "[{label}] singlet-triplet gap {gap_ev:.4} eV is not a plausible a^1(Delta_g) \
         excitation energy"
    );

    // A rotation between the two open (pi_g^*) orbitals alone must be
    // nonredundant and must not lower the converged energy further -- i.e.
    // the solution should already be stationary against open-open mixing,
    // not merely against closed-open/open-virtual rotations.
    let pairs = nonredundant_pairs(&spec, solution.orbitals.len_of(Axis(1)));
    let open_open_index = pairs
        .iter()
        .position(|(p, q)| *p == closed + 1 && *q == closed)
        .unwrap_or_else(|| panic!("the two open orbitals must form a nonredundant pair ({label})"));
    let mut probe = vec![0.0; pairs.len()];
    probe[open_open_index] = 1.0e-3;
    let rotation = rotation_from_step(&probe, &pairs, solution.orbitals.len_of(Axis(1))).unwrap();
    let displaced = solution.orbitals.dot(&rotation);
    let displaced_energy = context.evaluate(&displaced, &spec).unwrap().energy;
    assert!(
        displaced_energy >= solution.evaluation.energy - OPEN_OPEN_PROBE_TOLERANCE,
        "[{label}] an open-open rotation lowered the energy further: {} -> {}",
        solution.evaluation.energy,
        displaced_energy
    );
}

/// Largest energy decrease an open-open probe rotation may produce and still
/// count as stationary. The solvers stop at a maximum orbital gradient of
/// 5e-5 (their `gradient_tolerance`), so a 1e-3 rotation can lower the
/// energy by up to about 5e-5 * 1e-3 = 5e-8 Eh through the residual gradient
/// alone; the earlier 1e-8 bound was tighter than the convergence criterion
/// it was checking and failed on residuals of 1-3e-8.
const OPEN_OPEN_PROBE_TOLERANCE: f64 = 1.0e-7;

#[test]
fn o2_first_excited_singlet_delta_g_converges_above_the_triplet_ground_state_pbe() {
    run_case("PBE", 0.0, || {
        LibxcAssembledGga::parse("gga_x_pbe+gga_c_pbe").expect("PBE must be available via LibXC")
    });
}

#[test]
fn o2_first_excited_singlet_delta_g_converges_above_the_triplet_ground_state_pbe0() {
    let fraction = LibxcHybridGga::new("hyb_gga_xc_pbeh")
        .expect("PBE0 must be available via LibXC")
        .exact_exchange_fraction();
    run_case("PBE0", fraction, || {
        LibxcHybridGga::new("hyb_gga_xc_pbeh").expect("PBE0 must be available via LibXC")
    });
}
