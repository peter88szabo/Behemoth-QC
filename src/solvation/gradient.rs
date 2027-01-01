//! Nuclear gradient of the continuum solvation free energy.
//!
//! # Why it is shorter than it looks
//!
//! The free energy written as a functional of both the density and the
//! surface charges,
//!
//! ```text
//! G[rho, q] = E_0[rho] + V_NN + V[rho] . q + (1 / 2f) q^T S q
//! ```
//!
//! is stationary in *both*. Setting `dG/dq = 0` gives the conductor equation
//! `S q = -f V`, and substituting it back gives the familiar
//! `G = E_0 + V_NN + (1/2) V . q`. The density is stationary because the SCF
//! converged. So the total derivative with respect to a nuclear coordinate is
//! the *explicit* derivative alone -- neither `drho/dR` nor `dq/dR` appears:
//!
//! ```text
//! dG/dR_A = [dE_0/dR_A]_rho + dV_NN/dR_A       <- ordinary SCF gradient terms
//!         + sum_i q_i dV_i/dR_A                 <- charges act on a moving solute
//!         + (1 / 2f) q^T (dS/dR_A) q            <- the surface deforms
//! ```
//!
//! The first line is what any point-charge-embedded SCF gradient already
//! computes, Pulay terms included. The second splits in two: the part with the
//! tesserae held fixed is also in that gradient, and the remainder is the
//! force *on* each tessera, projected onto the atom whose sphere carries it.
//! Only the third line is new, and it is what this module computes, together
//! with that projection.
//!
//! # What deforms
//!
//! A tessera rides on its own atom, so `dr_i/dR_A` is the identity when `A`
//! owns it and zero otherwise -- the surface points do not rotate. The
//! *areas* are the subtle part: under smooth burial each area carries a
//! switching weight that depends on every nearby sphere, so `dS/dR_A` has a
//! term for every atom whose switching shell any tessera currently occupies,
//! not merely for the two atoms owning the pair. Dropping that term leaves a
//! gradient that looks plausible and disagrees with finite differences
//! exactly where atoms are close enough to matter.

use anyhow::{ensure, Result};

use super::cavity::Cavity;
use super::conductor::{SurfaceElements, GAUSSIAN_EXPONENT_SCALE, SELF_ENERGY_SCALE};

/// `(1 / 2f) q^T (dS/dR_A) q` for every atom.
///
/// `scale` is `f(eps)`; `q` are the converged surface charges.
pub fn conductor_matrix_gradient(
    cavity: &Cavity,
    q: &[f64],
    elements: SurfaceElements,
    scale: f64,
    atoms: usize,
) -> Result<Vec<[f64; 3]>> {
    conductor_matrix_gradient_bilinear(cavity, q, q, elements, scale, atoms)
}

/// The bilinear form of [`conductor_matrix_gradient`].
///
/// Differentiates `(1/2 scale) a^T S b` rather than `(1/2 scale) q^T S q`. The
/// two coincide when `a == b`, which is the ground state, where the free
/// energy is quadratic in one charge vector.
///
/// An excited state is not. Its solvation terms pair *different* densities --
/// the relaxed difference density against the ground-state field, and the
/// transition density against its own -- so the conductor matrix is
/// differentiated between two charge vectors. Because `S` is symmetric, the
/// off-diagonal pair carries `a_i b_j + a_j b_i` where the diagonal case
/// carries `2 q_i q_j`, and the diagonal carries `a_i b_i` in place of
/// `q_i^2`; everything else is unchanged.
pub fn conductor_matrix_gradient_bilinear(
    cavity: &Cavity,
    a: &[f64],
    b: &[f64],
    elements: SurfaceElements,
    scale: f64,
    atoms: usize,
) -> Result<Vec<[f64; 3]>> {
    ensure!(
        a.len() == cavity.len() && b.len() == cavity.len(),
        "one charge per tessera is required in both charge vectors"
    );
    ensure!(scale != 0.0, "the dielectric scaling must not vanish");
    let n = cavity.len();
    let mut gradient = vec![[0.0f64; 3]; atoms];
    let prefactor = 1.0 / (2.0 * scale);

    // Gaussian exponents and their derivatives with respect to the area.
    // zeta = C / sqrt(a), so dzeta/da = -zeta / (2a).
    let zeta: Vec<f64> = cavity.tesserae.iter().map(|t| GAUSSIAN_EXPONENT_SCALE / t.area.sqrt()).collect();

    // --- off-diagonal: positions and, through the areas, the weights ------
    for i in 0..n {
        let ti = &cavity.tesserae[i];
        for j in 0..i {
            let tj = &cavity.tesserae[j];
            let d = [
                ti.position[0] - tj.position[0],
                ti.position[1] - tj.position[1],
                ti.position[2] - tj.position[2],
            ];
            let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let r = r2.sqrt();
            ensure!(r > 1e-10, "tesserae {i} and {j} coincide");
            // The pair enters S twice. In `a^T S b` that is `a_i b_j +
            // a_j b_i`, which collapses to `2 q_i q_j` when the two charge
            // vectors are the same.
            let pair = (a[i] * b[j] + a[j] * b[i]) * prefactor;

            let (ds_dr, ds_dzeta_i, ds_dzeta_j) = match elements {
                SurfaceElements::Point => (-1.0 / r2, 0.0, 0.0),
                SurfaceElements::Gaussian => {
                    let (zi, zj) = (zeta[i], zeta[j]);
                    let sum = zi * zi + zj * zj;
                    let z = zi * zj / sum.sqrt();
                    // S = 2 z F_0(T)/sqrt(pi), T = (z r)^2. Using
                    // F'_0 = -F_1 avoids subtracting two terms of order
                    // 1/r in the short-range radial derivative. The width
                    // derivative follows from F_0 - 2 T F_1 = exp(-T).
                    let t = (z * r).powi(2);
                    let mut boys = [0.0; 2];
                    crate::numeric::boys::boys_sequence(1, t, &mut boys);
                    let ds_dr = -2.0 * std::f64::consts::FRAC_2_SQRT_PI
                        * z.powi(3) * r * boys[1];
                    let ds_dz = std::f64::consts::FRAC_2_SQRT_PI * (-t).exp();
                    // dz/dzeta_i = zeta_j^3 / (zeta_i^2 + zeta_j^2)^{3/2}
                    let dz_dzi = zj * zj * zj / (sum * sum.sqrt());
                    let dz_dzj = zi * zi * zi / (sum * sum.sqrt());
                    (ds_dr, ds_dz * dz_dzi, ds_dz * dz_dzj)
                }
            };

            // Positions: tessera i rides atom(i), j rides atom(j).
            let unit = [d[0] / r, d[1] / r, d[2] / r];
            for axis in 0..3 {
                let force = pair * ds_dr * unit[axis];
                gradient[ti.atom][axis] += force;
                gradient[tj.atom][axis] -= force;
            }

            // Areas, through the switching weights. a = base * w, so
            // da/dR = base * dw/dR, and dzeta/dR = (dzeta/da)(da/dR).
            if ds_dzeta_i != 0.0 {
                accumulate_area_term(&mut gradient, cavity, i, &zeta, pair * ds_dzeta_i);
            }
            if ds_dzeta_j != 0.0 {
                accumulate_area_term(&mut gradient, cavity, j, &zeta, pair * ds_dzeta_j);
            }
        }
    }

    // --- diagonal: area only ----------------------------------------------
    // S_ii = C_self sqrt(4 pi / a_i), so dS_ii/da = -S_ii / (2 a).
    for i in 0..n {
        let ti = &cavity.tesserae[i];
        if ti.weight_gradient.is_empty() {
            continue;
        }
        let s_ii = SELF_ENERGY_SCALE * (4.0 * std::f64::consts::PI / ti.area).sqrt();
        let ds_da = -0.5 * s_ii / ti.area;
        let base = base_area(cavity, i);
        let coefficient = a[i] * b[i] * prefactor * ds_da * base;
        for &(atom, dw) in &ti.weight_gradient {
            for axis in 0..3 {
                gradient[atom][axis] += coefficient * dw[axis];
            }
        }
    }

    Ok(gradient)
}

/// The unswitched area of tessera `i`, i.e. `area / weight`.
///
/// Taken as the ratio rather than recomputed from the Lebedev weight, so this
/// module needs to know nothing about how the cavity was discretised.
#[inline]
fn base_area(cavity: &Cavity, i: usize) -> f64 {
    let t = &cavity.tesserae[i];
    if t.weight > 0.0 {
        t.area / t.weight
    } else {
        0.0
    }
}

/// Adds `coefficient * dzeta_i/dR` to the gradient, for every atom the
/// weight of tessera `i` depends on.
fn accumulate_area_term(
    gradient: &mut [[f64; 3]],
    cavity: &Cavity,
    i: usize,
    zeta: &[f64],
    coefficient: f64,
) {
    let t = &cavity.tesserae[i];
    if t.weight_gradient.is_empty() {
        return;
    }
    // dzeta/da = -zeta / (2a), da/dR = base * dw/dR.
    let factor = coefficient * (-zeta[i] / (2.0 * t.area)) * base_area(cavity, i);
    for &(atom, dw) in &t.weight_gradient {
        for axis in 0..3 {
            gradient[atom][axis] += factor * dw[axis];
        }
    }
}

/// Projects forces acting on the tesserae onto the atoms whose spheres carry
/// them.
///
/// A tessera is rigidly attached to its own sphere -- it translates with the
/// atom and does not rotate -- so `dr_i/dR_A` is the identity for the owning
/// atom and zero for every other. That makes this a sum, not a matrix
/// product, and it is the only way the force on a surface charge reaches the
/// nuclei.
pub fn project_tessera_forces(cavity: &Cavity, forces: &[[f64; 3]], atoms: usize) -> Result<Vec<[f64; 3]>> {
    ensure!(forces.len() == cavity.len(), "one force per tessera is required");
    let mut gradient = vec![[0.0f64; 3]; atoms];
    for (tessera, force) in cavity.tesserae.iter().zip(forces) {
        for axis in 0..3 {
            gradient[tessera.atom][axis] += force[axis];
        }
    }
    Ok(gradient)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solvation::cavity::Cavity;
    use crate::solvation::conductor::{ConductorSolver, Scaling};
    use crate::solvation::switching::DEFAULT_SWITCHING_WIDTH;

    /// A solute of fixed point charges, so the potential at the surface is
    /// analytic and the whole geometric machinery can be differentiated
    /// exactly.
    struct Solute {
        centres: Vec<[f64; 3]>,
        radii: Vec<f64>,
        charges: Vec<f64>,
    }

    impl Solute {
        fn water() -> Self {
            Self {
                centres: vec![[0.0, 0.0, 0.0], [1.81, 0.0, 0.0], [-0.45, 1.75, 0.0]],
                radii: vec![3.446, 2.494, 2.494],
                charges: vec![-0.82, 0.41, 0.41],
            }
        }

        /// `V_i`, the solute potential at each tessera.
        fn potential(&self, cavity: &Cavity) -> Vec<f64> {
            cavity
                .tesserae
                .iter()
                .map(|t| {
                    self.centres
                        .iter()
                        .zip(&self.charges)
                        .map(|(c, &z)| {
                            let d = [t.position[0] - c[0], t.position[1] - c[1], t.position[2] - c[2]];
                            z / (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
                        })
                        .sum()
                })
                .collect()
        }

        /// `G = (1/2) V . q` for this geometry.
        fn energy(&self, epsilon: f64, points: usize) -> f64 {
            let cavity =
                Cavity::build_smooth(&self.centres, &self.radii, points, DEFAULT_SWITCHING_WIDTH).unwrap();
            let solver = ConductorSolver::new(&cavity, epsilon, Scaling::CPcm).unwrap();
            let v = self.potential(&cavity);
            let q = solver.charges(&v).unwrap();
            ConductorSolver::energy(&v, &q)
        }

        /// The analytic gradient of that energy.
        fn gradient(&self, epsilon: f64, points: usize) -> Vec<[f64; 3]> {
            let cavity =
                Cavity::build_smooth(&self.centres, &self.radii, points, DEFAULT_SWITCHING_WIDTH).unwrap();
            let solver = ConductorSolver::new(&cavity, epsilon, Scaling::CPcm).unwrap();
            let v = self.potential(&cavity);
            let q = solver.charges(&v).unwrap();
            let atoms = self.centres.len();

            // The surface term, (1 / 2f) q^T dS/dR q.
            let mut gradient = conductor_matrix_gradient(
                &cavity, &q, crate::solvation::SurfaceElements::Gaussian, solver.scale(), atoms,
            )
            .unwrap();

            // sum_i q_i dV_i/dR_A, with the tesserae held fixed: the force of
            // each surface charge on each nucleus.
            for (i, tessera) in cavity.tesserae.iter().enumerate() {
                for (a, (centre, &z)) in self.centres.iter().zip(&self.charges).enumerate() {
                    let d = [
                        tessera.position[0] - centre[0],
                        tessera.position[1] - centre[1],
                        tessera.position[2] - centre[2],
                    ];
                    let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    let r = r2.sqrt();
                    let scale = q[i] * z / (r2 * r);
                    for axis in 0..3 {
                        gradient[a][axis] += scale * d[axis];
                    }
                }
            }

            // ...and the remainder, the force on each tessera, projected onto
            // the atom that carries it.
            let forces: Vec<[f64; 3]> = cavity
                .tesserae
                .iter()
                .enumerate()
                .map(|(i, tessera)| {
                    let mut force = [0.0f64; 3];
                    for (centre, &z) in self.centres.iter().zip(&self.charges) {
                        let d = [
                            tessera.position[0] - centre[0],
                            tessera.position[1] - centre[1],
                            tessera.position[2] - centre[2],
                        ];
                        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                        let r = r2.sqrt();
                        let scale = -q[i] * z / (r2 * r);
                        for axis in 0..3 {
                            force[axis] += scale * d[axis];
                        }
                    }
                    force
                })
                .collect();
            let projected = project_tessera_forces(&cavity, &forces, atoms).unwrap();
            for (g, p) in gradient.iter_mut().zip(&projected) {
                for axis in 0..3 {
                    g[axis] += p[axis];
                }
            }
            gradient
        }
    }

    /// Two hydrogen cavities nearly share a pair of angular points here.
    /// Opposite probe charges excite the small antisymmetric eigenmode of
    /// the conductor. The energy in Eh must be differentiable on the same
    /// cavity branch, including the derivative of each burial weight.
    #[test]
    fn gaussian_contact_keeps_the_solve_and_its_derivative_consistent() {
        let radius = 1.2 * crate::solvation::bondi_radius("H").unwrap();
        let epsilon = 78.39;
        let h = 2.0e-6; // bohr, well inside the separation of the two sites
        for (points, distance_angstrom) in [(50, 2.64005), (50, 2.642), (110, 1.2622)] {
            let at = |dz: f64| Solute {
                centres: vec![[0.0; 3], [0.0, 0.0, distance_angstrom / 0.529_177_210_903 + dz]],
                radii: vec![radius; 2],
                charges: vec![-0.5, 0.5],
            };
            let g = at(0.0).gradient(epsilon, points);
            let fd = (at(h).energy(epsilon, points) - at(-h).energy(epsilon, points)) / (2.0 * h);
            assert!((g[1][2] - fd).abs() < 2.0e-7, "{points} {distance_angstrom} {g:?} {fd}");
            assert!((g[0][2] + g[1][2]).abs() < 1.0e-9);
        }
    }

    /// The whole solvation gradient against central finite differences of the
    /// energy, on every atom and every axis.
    ///
    /// This is the test the module exists to pass. It exercises the switching
    /// weights, their derivatives, the conductor matrix's dependence on both
    /// tessera positions and tessera areas, and the projection of surface
    /// forces onto the atoms. Only the response of the electron density is
    /// absent, and that is handled by the SCF gradient machinery rather than
    /// here.
    #[test]
    fn the_solvation_gradient_matches_finite_differences() {
        let epsilon = 78.39;
        // A dense angular grid: the finite difference compares two separately
        // discretised cavities, so a coarse grid puts quadrature noise into
        // the reference, not into the analytic gradient.
        let points = 302;
        let base = Solute::water();
        let analytic = base.gradient(epsilon, points);

        let h = 2.0e-4;
        let mut worst = 0.0f64;
        for atom in 0..base.centres.len() {
            for axis in 0..3 {
                let mut plus = Solute::water();
                plus.centres[atom][axis] += h;
                let mut minus = Solute::water();
                minus.centres[atom][axis] -= h;
                let numeric = (plus.energy(epsilon, points) - minus.energy(epsilon, points)) / (2.0 * h);
                let error = (analytic[atom][axis] - numeric).abs();
                worst = worst.max(error);
                assert!(
                    error < 2.0e-4 + 2.0e-2 * numeric.abs(),
                    "atom {atom} axis {axis}: analytic {:.8}, numeric {numeric:.8}, error {error:.2e}",
                    analytic[atom][axis]
                );
            }
        }
        assert!(worst > 0.0, "the fixture produced no gradient at all");
        println!("  worst gradient error {worst:.3e} Eh/bohr");
    }

    /// Translating the whole solute must cost nothing, so the gradient must
    /// sum to zero. This catches a sign or a missing term that a
    /// finite-difference check on one geometry can miss.
    #[test]
    fn the_solvation_gradient_carries_no_net_force() {
        let solute = Solute::water();
        let gradient = solute.gradient(78.39, 434);
        for axis in 0..3 {
            let net: f64 = gradient.iter().map(|g| g[axis]).sum();
            assert!(
                net.abs() < 1.0e-6,
                "axis {axis} carries a net force of {net:.3e} Eh/bohr"
            );
        }
    }
}
