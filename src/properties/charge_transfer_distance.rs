//! The charge-transfer character of an excitation, from its difference density.
//!
//! An excitation moves electron density from somewhere to somewhere else.
//! Splitting the difference density into the part that increases and the part
//! that decreases,
//!
//! ```text
//! rho_+(r) = max(delta_rho(r), 0)        where density arrives
//! rho_-(r) = max(-delta_rho(r), 0)       where it leaves
//! ```
//!
//! gives two positive distributions carrying the same charge `q_CT`. Their
//! barycentres `R_+` and `R_-` locate the acceptor and donor regions, and the
//! distance between them,
//!
//! ```text
//! D_CT = |R_+ - R_-|
//! ```
//!
//! is the charge-transfer distance of Le Bahers, Adamo and Ciofini
//! (*J. Chem. Theory Comput.* **7**, 2498 (2011)). A local excitation has
//! `D_CT` below an angstrom or so; a through-space charge transfer has several.
//!
//! # Why it is worth computing before trusting anything else
//!
//! Semilocal functionals fail for long-range charge transfer, and they fail
//! quietly: the excitation energy comes out too low with nothing else in the
//! output to say so. A large `D_CT` from a GGA is the warning that the state
//! needs a range-separated functional before its energy, its gradient, or its
//! spectrum is believed. This is a diagnostic first and a property second.
//!
//! # Which density
//!
//! Any AO difference-density matrix. The relaxed one, `P = T + Z`, is the
//! physically right choice for a property, and it integrates to zero
//! electrons, which is checked. The unrelaxed `T` is what the original
//! reference used and is also accepted; the two differ by the orbital
//! relaxation, which is often small for this purpose and occasionally not.

use anyhow::{ensure, Result};
use ndarray::Array2;

use crate::correlation::dft::{MolecularGrid, PreparedAoBasis};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::molecule::Molecule;

/// Where an excitation takes charge from and where it puts it.
#[derive(Debug, Clone, PartialEq)]
pub struct ChargeTransferDistance {
    /// The charge transferred, in electrons: `integral rho_+ = integral rho_-`.
    pub transferred_charge: f64,
    /// Barycentre of the density that arrives, in bohr.
    pub acceptor_centroid: [f64; 3],
    /// Barycentre of the density that leaves, in bohr.
    pub donor_centroid: [f64; 3],
    /// `|R_+ - R_-|`, in bohr.
    pub distance_bohr: f64,
    /// The dipole change implied by the transfer, `q_CT * D_CT`, in atomic
    /// units. Comparable with the excited-minus-ground dipole difference; the
    /// two agree when the difference density is a clean two-lobe transfer.
    pub transfer_dipole: f64,
    /// `integral rho_+ - integral rho_-`, which should vanish for any
    /// difference density and is reported as a quadrature check.
    pub charge_imbalance: f64,
}

impl ChargeTransferDistance {
    /// `distance_bohr` in angstrom, which is how the literature quotes it.
    pub fn distance_angstrom(&self) -> f64 {
        self.distance_bohr * 0.529_177_210_9
    }
}

/// The charge-transfer distance of an AO difference density.
///
/// `difference` is the spin-summed difference density in `representation`.
/// The grid is any molecular quadrature; the DFT grid the reference was
/// converged on is the natural choice.
pub fn charge_transfer_distance(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    difference: &Array2<f64>,
) -> Result<ChargeTransferDistance> {
    charge_transfer_diagnostic(molecule, representation, grid, difference)?
        .map_err(anyhow::Error::msg)
}

/// An undefined centroid is an analysis outcome, independent of the force.
/// The reason travels with the state, including in non-printing API calls.
pub type ChargeTransferDiagnostic = std::result::Result<ChargeTransferDistance, String>;

/// Check the state density before separating failures of the optional grid
/// analysis. A malformed AO matrix still invalidates the response. A valid
/// matrix with no positive or negative lobe has no pair of centroids.
pub(crate) fn charge_transfer_diagnostic(
    molecule: &Molecule,
    representation: RhfBasisRepresentation,
    grid: &MolecularGrid,
    difference: &Array2<f64>,
) -> Result<ChargeTransferDiagnostic> {
    let basis = PreparedAoBasis::new(molecule, representation)?;
    let n = basis.number_of_aos();
    ensure!(
        difference.dim() == (n, n),
        "the difference density is {:?} but the basis has {n} functions",
        difference.dim()
    );
    ensure!(
        difference.iter().all(|v| v.is_finite()),
        "the difference density contains a non-finite value"
    );

    Ok(integrate_centroids(&basis, grid, difference).map_err(|error| format!("{error:#}")))
}

/// Integrate the positive and negative parts separately (electrons). Each
/// first moment in e bohr requires its own nonzero charge for normalization.
/// No distance is defined if either denominator vanishes.
fn integrate_centroids(
    basis: &PreparedAoBasis,
    grid: &MolecularGrid,
    difference: &Array2<f64>,
) -> Result<ChargeTransferDistance> {
    let n = basis.number_of_aos();
    let mut plus_charge = 0.0;
    let mut minus_charge = 0.0;
    let mut plus_moment = [0.0f64; 3];
    let mut minus_moment = [0.0f64; 3];

    const BATCH: usize = 512;
    for start in (0..grid.len()).step_by(BATCH) {
        let end = (start + BATCH).min(grid.len());
        let ao = basis.evaluate_batch(grid.batch(start..end));
        // rho(r_g) = sum_{mu nu} P_{mu nu} chi_mu(r_g) chi_nu(r_g), as
        // (P chi)_mu . chi_mu summed over mu.
        let contracted = difference.dot(&ao);
        for (local, global) in (start..end).enumerate() {
            let density: f64 = (0..n)
                .map(|mu| ao[(mu, local)] * contracted[(mu, local)])
                .sum();
            ensure!(
                density.is_finite(),
                "non-finite density on the charge-transfer grid"
            );
            let weight = grid.weights()[global];
            let point = grid.point(global);
            if density > 0.0 {
                plus_charge += weight * density;
                for axis in 0..3 {
                    plus_moment[axis] += weight * density * point[axis];
                }
            } else if density < 0.0 {
                minus_charge -= weight * density;
                for axis in 0..3 {
                    minus_moment[axis] -= weight * density * point[axis];
                }
            }
        }
    }

    ensure!(
        plus_charge > 0.0 && minus_charge > 0.0,
        "charge-transfer centroids require both a positive and a negative region"
    );
    let acceptor_centroid: [f64; 3] = std::array::from_fn(|a| plus_moment[a] / plus_charge);
    let donor_centroid: [f64; 3] = std::array::from_fn(|a| minus_moment[a] / minus_charge);
    let distance_bohr = (0..3)
        .map(|a| (acceptor_centroid[a] - donor_centroid[a]).powi(2))
        .sum::<f64>()
        .sqrt();
    // The two integrals agree up to quadrature error; their mean is the
    // transferred charge and their difference the check.
    let transferred_charge = 0.5 * (plus_charge + minus_charge);

    ensure!(
        (transferred_charge * distance_bohr).is_finite(),
        "charge-transfer centroid or dipole is not finite"
    );
    Ok(ChargeTransferDistance {
        transferred_charge,
        acceptor_centroid,
        donor_centroid,
        distance_bohr,
        transfer_dipole: transferred_charge * distance_bohr,
        charge_imbalance: plus_charge - minus_charge,
    })
}
