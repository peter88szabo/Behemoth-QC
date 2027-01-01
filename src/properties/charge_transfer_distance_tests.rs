//! The charge-transfer distance, on difference densities built by hand.
//!
//! A real excitation's difference density is whatever the response solver
//! produces, which makes it a poor test: nothing says where its centroids
//! should be. These tests instead build difference densities whose donor and
//! acceptor regions are known in advance -- a basis function on one atom
//! against a basis function on another -- so the answer can be stated before
//! the code runs.

use ndarray::Array2;

use crate::correlation::dft::{MolecularGrid, MolecularGridOptions, PreparedAoBasis};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::overlap::overlap_ao_pair;
use crate::molecule::Molecule;

use super::charge_transfer_distance::{charge_transfer_diagnostic, charge_transfer_distance};

const REPRESENTATION: RhfBasisRepresentation = RhfBasisRepresentation::Cartesian;
/// Two hydrogens far enough apart that their tight basis functions barely
/// overlap, so each lobe of the difference density sits on its own nucleus and
/// the expected distance is simply the separation.
const SEPARATION_ANGSTROM: f64 = 3.0;

fn stretched_dihydrogen() -> Molecule {
    Molecule::new(&format!(
        "\
H 0.0000 0.0000 0.0000
H 0.0000 0.0000 {SEPARATION_ANGSTROM:.4}"
    ))
    .name("ct_distance")
    .charge(0)
    .multi(1)
    .basis("def2-svp")
}

fn grid(molecule: &Molecule) -> MolecularGrid {
    MolecularGrid::build(molecule, &MolecularGridOptions::default()).unwrap()
}

/// The first basis function on each atom, which for def2-SVP hydrogen is the
/// tightest contracted s shell -- compact enough that its density is
/// essentially all within a fraction of a bohr of its own nucleus.
fn first_ao_of_each_atom(basis: &PreparedAoBasis) -> (usize, usize) {
    let atoms = basis.ao_atom_indices();
    let first = atoms.iter().position(|&a| a == 0).unwrap();
    let second = atoms.iter().position(|&a| a == 1).unwrap();
    (first, second)
}

/// The analytic self-overlap `S_uu` of one AO, from the integral code rather
/// than from a grid.
///
/// This is needed because a *contracted* basis function is not normalised to
/// unit self-overlap in this code -- primitives are normalised and the
/// contraction's norm is left to the overlap matrix, which is the usual
/// convention. The tightest def2-SVP hydrogen s function has `S_uu` near 0.35,
/// so a density matrix carrying `1` on it holds 0.35 electrons, not one.
/// Dividing by `S_uu` makes the difference density move exactly one electron,
/// and because the number comes from the analytic integrals, the comparison
/// doubles as a check of the grid against them.
fn self_overlap(molecule: &Molecule, ao: usize) -> f64 {
    let mut prepared = molecule.clone();
    prepared.flatten_atom_orbital_info_for_hamiltonian();
    let data = &prepared.ao_data_flat[ao];
    overlap_ao_pair(
        &data.lquant,
        &data.lquant,
        &data.exps,
        &data.exps,
        &data.coeffs,
        &data.coeffs,
        &data.center,
        &data.center,
    )
}

/// A difference density that moves exactly one electron from `donor` to
/// `acceptor`, each scaled by its own analytic self-overlap.
fn one_electron_transfer(
    molecule: &Molecule,
    n_ao: usize,
    donor: usize,
    acceptor: usize,
) -> Array2<f64> {
    let mut difference = Array2::<f64>::zeros((n_ao, n_ao));
    difference[(donor, donor)] = -1.0 / self_overlap(molecule, donor);
    difference[(acceptor, acceptor)] = 1.0 / self_overlap(molecule, acceptor);
    difference
}

/// Moving one electron's worth of density from one atom to the other gives a
/// charge-transfer distance equal to the separation.
///
/// The difference density is diagonal: `-c` on the first atom's s function and
/// `+c` on the second's. Its positive region is then the second function's
/// density and its negative region the first's, so the barycentres land on the
/// two nuclei and `D_CT` is the internuclear distance.
///
/// The agreement is not exact and should not be: the two functions overlap
/// slightly, so near the midpoint the difference of the two squares decides
/// the sign rather than either function alone, which pulls both centroids a
/// little inwards. At three angstroms that is a per-cent effect.
#[test]
fn moving_density_between_two_atoms_recovers_their_separation() {
    const BOHR_PER_ANGSTROM: f64 = 1.0 / 0.529_177_210_9;
    let molecule = stretched_dihydrogen();
    let basis = PreparedAoBasis::new(&molecule, REPRESENTATION).unwrap();
    let (donor, acceptor) = first_ao_of_each_atom(&basis);

    let difference = one_electron_transfer(&molecule, basis.number_of_aos(), donor, acceptor);

    let result =
        charge_transfer_distance(&molecule, REPRESENTATION, &grid(&molecule), &difference).unwrap();

    let expected_bohr = SEPARATION_ANGSTROM * BOHR_PER_ANGSTROM;
    println!(
        "D_CT = {:.4} bohr ({:.4} A), expected {:.4} bohr; q_CT = {:.4} e, imbalance {:.2e}",
        result.distance_bohr,
        result.distance_angstrom(),
        expected_bohr,
        result.transferred_charge,
        result.charge_imbalance
    );
    assert!(
        (result.distance_bohr - expected_bohr).abs() / expected_bohr < 0.05,
        "D_CT {} bohr should be within 5% of the separation {expected_bohr} bohr",
        result.distance_bohr
    );
    // The acceptor sits on the second atom, at positive z, and the donor on
    // the first, at the origin. Getting these the wrong way round would still
    // give the right distance, so the direction is checked separately.
    assert!(
        result.acceptor_centroid[2] > result.donor_centroid[2],
        "density must arrive at the atom it was moved to: acceptor z {} vs donor z {}",
        result.acceptor_centroid[2],
        result.donor_centroid[2]
    );
    assert!(
        result.donor_centroid[2].abs() < 0.2,
        "the donor centroid belongs near the origin, got z = {}",
        result.donor_centroid[2]
    );
}

/// A transfer scaled to one electron by the analytic overlap integrates to one
/// electron on the grid, and its two halves balance.
///
/// The charge is the interesting half: the scaling comes from the analytic
/// one-electron integrals and the result from the numerical grid, so agreement
/// means the two independent routes to the same integral concur. The imbalance
/// is weaker evidence than it looks -- the two atoms are equivalent here, so
/// grid error largely cancels between the lobes by symmetry -- but it would
/// still catch an asymmetric mistake in the barycentre accumulation.
#[test]
fn the_transferred_charge_is_balanced_and_normalised() {
    let molecule = stretched_dihydrogen();
    let basis = PreparedAoBasis::new(&molecule, REPRESENTATION).unwrap();
    let (donor, acceptor) = first_ao_of_each_atom(&basis);

    let difference = one_electron_transfer(&molecule, basis.number_of_aos(), donor, acceptor);

    let result =
        charge_transfer_distance(&molecule, REPRESENTATION, &grid(&molecule), &difference).unwrap();

    println!(
        "q_CT = {:.8} e (grid) against 1 electron (analytic overlap), imbalance {:.2e}",
        result.transferred_charge, result.charge_imbalance
    );
    assert!(
        result.charge_imbalance.abs() < 1e-6,
        "a difference density integrates to zero; imbalance {}",
        result.charge_imbalance
    );
    // The grid integral of a density built to hold one electron analytically.
    // The small shortfall is the overlap region, where the two lobes cancel
    // rather than counting separately, plus the quadrature's own error.
    assert!(
        (result.transferred_charge - 1.0).abs() < 1e-3,
        "the transfer was scaled to one electron, the grid finds {}",
        result.transferred_charge
    );
    assert!(
        (result.transfer_dipole - result.transferred_charge * result.distance_bohr).abs() < 1e-12,
        "the transfer dipole is q_CT times D_CT by definition"
    );
}

/// A difference density symmetric about the molecular centre transfers no
/// charge anywhere, and must give a distance of zero rather than a small
/// arbitrary number.
///
/// Both lobes are then the same shape in the same place, so the two centroids
/// coincide. This is what a purely local excitation looks like in the limit,
/// and it is the case a sign error in the barycentre accumulation would get
/// visibly wrong.
#[test]
fn a_symmetric_difference_density_transfers_nothing() {
    let molecule = stretched_dihydrogen();
    let basis = PreparedAoBasis::new(&molecule, REPRESENTATION).unwrap();
    let atoms = basis.ao_atom_indices();
    // On each atom: gain in its first function, loss in its second. Symmetric
    // under the exchange of the two atoms, so nothing moves between them.
    let mut difference = Array2::<f64>::zeros((basis.number_of_aos(), basis.number_of_aos()));
    for atom in 0..2 {
        let on_atom: Vec<usize> = (0..basis.number_of_aos())
            .filter(|&ao| atoms[ao] == atom)
            .collect();
        difference[(on_atom[0], on_atom[0])] = 1.0;
        difference[(on_atom[1], on_atom[1])] = -1.0;
    }

    let result =
        charge_transfer_distance(&molecule, REPRESENTATION, &grid(&molecule), &difference).unwrap();

    println!("symmetric case: D_CT = {:.3e} bohr", result.distance_bohr);
    assert!(
        result.distance_bohr < 1e-6,
        "a symmetric difference density has coincident centroids, got {} bohr",
        result.distance_bohr
    );
}

/// Neither zero transfer nor a single lobe defines a centroid separation.
/// The outer error is reserved for invalid state data. The strict public
/// property call still requires a measurable distance.
#[test]
fn the_gradient_distinguishes_undefined_transfer_from_invalid_density() {
    let molecule = stretched_dihydrogen();
    let n = PreparedAoBasis::new(&molecule, REPRESENTATION)
        .unwrap()
        .number_of_aos();
    let grid = grid(&molecule);
    let diagnose =
        |d: &Array2<f64>| charge_transfer_diagnostic(&molecule, REPRESENTATION, &grid, d);
    let mut density = Array2::zeros((n, n));
    for amplitude in [0.0, 1.0, -1.0] {
        density[(0, 0)] = amplitude;
        assert!(diagnose(&density)
            .unwrap()
            .unwrap_err()
            .contains("negative"));
        assert!(charge_transfer_distance(&molecule, REPRESENTATION, &grid, &density).is_err());
    }
    density[(0, 0)] = f64::NAN;
    assert!(diagnose(&density).is_err());
    assert!(diagnose(&Array2::zeros((n + 1, n + 1))).is_err());
}

/// A density of one sign everywhere is not a difference density, and is
/// refused rather than reported as an infinite or zero transfer.
#[test]
fn a_one_signed_density_is_refused() {
    let molecule = stretched_dihydrogen();
    let basis = PreparedAoBasis::new(&molecule, REPRESENTATION).unwrap();
    let mut difference = Array2::<f64>::zeros((basis.number_of_aos(), basis.number_of_aos()));
    for ao in 0..basis.number_of_aos() {
        difference[(ao, ao)] = 1.0;
    }

    let error = charge_transfer_distance(&molecule, REPRESENTATION, &grid(&molecule), &difference)
        .expect_err("an everywhere-positive density is not an excitation");
    assert!(
        error.to_string().contains("negative") || error.to_string().contains("positive"),
        "the message should name the missing region: {error}"
    );
}

/// A density of the wrong size is a caller error worth catching, since the
/// contraction would otherwise index out of the basis.
#[test]
fn a_mismatched_density_is_refused() {
    let molecule = stretched_dihydrogen();
    let difference = Array2::<f64>::zeros((3, 3));
    assert!(
        charge_transfer_distance(&molecule, REPRESENTATION, &grid(&molecule), &difference).is_err()
    );
}
