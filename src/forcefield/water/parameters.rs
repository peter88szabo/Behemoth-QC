//! SPC/Fw parameters, transcribed from Y. Wu, H. L. Tepper and G. A. Voth,
//! *J. Chem. Phys.* **124**, 024503 (2006), Table I, with the functional form
//! of their Eqs. (1) and (2):
//!
//! ```text
//! V_intra = (k_b/2) [ (r_OH1 - r0)^2 + (r_OH2 - r0)^2 ] + (k_a/2) (theta - theta0)^2
//! V_inter = sum_{i<j, different molecules} 4 eps_ij [ (s_ij/r)^12 - (s_ij/r)^6 ] + q_i q_j / r
//! ```
//!
//! The one-half is inside the paper's definition, so `k_b` and `k_a` below are
//! used as `0.5 * k * x^2`. Only oxygen carries a Lennard-Jones site. There
//! are no intramolecular nonbonded terms. Do not confuse this model with SPC,
//! SPC/E, SPC/Fd (which adds an H--H bond) or q-SPC/Fw.

use std::f64::consts::PI;

const KCAL_PER_MOL_TO_HARTREE: f64 = 1.0 / 627.509_474_063_1;
const ANGSTROM_TO_BOHR: f64 = 1.0 / 0.529_177_210_903;

/// The model's constants in atomic units (Hartree, bohr, radians, e).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpcFwParameters {
    /// Stretch force constant, Hartree/bohr^2, used as `0.5 k (r - r0)^2`.
    pub k_bond: f64,
    /// Equilibrium O--H length, bohr.
    pub r0: f64,
    /// Bend force constant, Hartree/rad^2, used as `0.5 k (theta - theta0)^2`.
    pub k_angle: f64,
    /// Equilibrium H--O--H angle, radians.
    pub theta0: f64,
    /// Oxygen Lennard-Jones well depth, Hartree.
    pub epsilon_oo: f64,
    /// Oxygen Lennard-Jones sigma, bohr.
    pub sigma_oo: f64,
    /// Partial charges, electron-charge units.
    pub q_o: f64,
    pub q_h: f64,
}

impl SpcFwParameters {
    /// Table I, SPC/Fw row, converted once from kcal/mol, Angstrom and degrees.
    pub fn published() -> Self {
        let k_bond_kcal_per_a2 = 1059.162;
        let r0_angstrom = 1.012;
        let k_angle_kcal_per_rad2 = 75.90;
        let theta0_degrees = 113.24;
        let epsilon_kcal = 0.155_425_3;
        let sigma_angstrom = 3.165_492;
        Self {
            k_bond: k_bond_kcal_per_a2 * KCAL_PER_MOL_TO_HARTREE / (ANGSTROM_TO_BOHR * ANGSTROM_TO_BOHR),
            r0: r0_angstrom * ANGSTROM_TO_BOHR,
            k_angle: k_angle_kcal_per_rad2 * KCAL_PER_MOL_TO_HARTREE,
            theta0: theta0_degrees * PI / 180.0,
            epsilon_oo: epsilon_kcal * KCAL_PER_MOL_TO_HARTREE,
            sigma_oo: sigma_angstrom * ANGSTROM_TO_BOHR,
            q_o: -0.82,
            q_h: 0.41,
        }
    }
}
