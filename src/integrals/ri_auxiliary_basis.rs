//! Auxiliary Gaussian basis data for resolution-of-the-identity methods.
//!
//! An auxiliary basis is deliberately independent from the orbital basis on a
//! molecule. It has its own role, shell ordering, angular representation, and
//! AO offsets, while every shell remains attached to a molecular atom so that
//! derivative integrals can be accumulated on the correct nucleus.


use anyhow::{bail, Context, Result};

use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::cartesian_to_spherical::{cartesian_to_spherical_transform, n_spherical};
use crate::integrals::kinetic_primitive_obarasaika::kinetic_prim_gau_obara_saika_sym;
use crate::integrals::nuclear_primitive_obarasaika::nuclear_prim_gau_obara_saika;
use crate::integrals::overlap_primitive_hybride_obarasaika::overlap_prim_gau_obara_saika_hybride;
use ndarray::Array2;
use crate::integrals::eri_mcmurchie::ContractedGaussian;
use crate::integrals::eri_obara_saika::{n_cart, os_shell_from_normalized_ao, OsShell};
use crate::molecule::Molecule;
use crate::utils::generate_lshells::generate_lshells;
use crate::utils::read_basis::parse_qchem_basis;

/// Declared purpose of an auxiliary basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxiliaryBasisRole {
    /// Fits the Coulomb matrix in Hartree-Fock or Kohn-Sham calculations.
    Coulomb,
    /// Fits Coulomb and supports an approximate exchange construction.
    CoulombExchange,
    /// Fits only post-Hartree-Fock correlation products.
    Correlation,
}

/// One auxiliary shell and its position in the selected angular representation.
#[derive(Clone, Debug)]
pub(crate) struct AuxiliaryShell {
    pub(crate) first_function: usize,
    pub(crate) atom_index: usize,
    pub(crate) shell: OsShell,
}

/// Atom-centered auxiliary basis used by RI correlation methods.
#[derive(Clone, Debug)]
pub struct RiAuxiliaryBasis {
    name: String,
    role: AuxiliaryBasisRole,
    representation: RhfBasisRepresentation,
    shells: Vec<AuxiliaryShell>,
    number_of_functions: usize,
}

impl RiAuxiliaryBasis {
    /// Loads a Coulomb-fitting auxiliary basis (commonly named JFIT).
    pub fn load_coulomb(
        molecule: &Molecule,
        basis_name: &str,
        representation: RhfBasisRepresentation,
    ) -> Result<Self> {
        Self::load(
            molecule,
            basis_name,
            representation,
            AuxiliaryBasisRole::Coulomb,
        )
    }

    /// Loads a Coulomb/exchange-fitting auxiliary basis (commonly named JKFIT).
    pub fn load_coulomb_exchange(
        molecule: &Molecule,
        basis_name: &str,
        representation: RhfBasisRepresentation,
    ) -> Result<Self> {
        Self::load(
            molecule,
            basis_name,
            representation,
            AuxiliaryBasisRole::CoulombExchange,
        )
    }

    /// Loads the aux_basis section of a library file for every molecular atom.
    pub fn load_correlation(
        molecule: &Molecule,
        basis_name: &str,
        representation: RhfBasisRepresentation,
    ) -> Result<Self> {
        Self::load(
            molecule,
            basis_name,
            representation,
            AuxiliaryBasisRole::Correlation,
        )
    }

    fn load(
        molecule: &Molecule,
        basis_name: &str,
        representation: RhfBasisRepresentation,
        role: AuxiliaryBasisRole,
    ) -> Result<Self> {
        let names = if let Some(encoded) = basis_name.strip_prefix("atomwise:") {
            let names = encoded.split('|').collect::<Vec<_>>();
            if names.len() != molecule.atom.len() {
                bail!(
                    "atom-wise RI auxiliary basis has {} entries for a {}-atom molecule",
                    names.len(),
                    molecule.atom.len()
                );
            }
            names
        } else {
            vec![basis_name; molecule.atom.len()]
        };
        let mut shells = Vec::new();
        let mut first_function = 0usize;

        for (atom_index, atom) in molecule.atom.iter().enumerate() {
            let atom_basis_name = names[atom_index];
            let text = crate::basis::data(atom_basis_name, crate::basis::Role::Auxiliary)
                .with_context(|| format!("auxiliary basis for atom {} ({})", atom_index + 1, atom.element))?;
            let raw_shells =
                parse_qchem_basis(text, atom_basis_name, "aux_basis", &atom.element)
                    .with_context(|| {
                        format!(
                            "could not load {:?} auxiliary basis `{}` for atom {} ({})",
                            role,
                            atom_basis_name,
                            atom_index + 1,
                            atom.element
                        )
                    })?;
            for raw in raw_shells {
                let cartesian_components = generate_lshells(&raw.orbital);
                let reference_angular = cartesian_components
                    .first()
                    .ok_or_else(|| anyhow::anyhow!("empty auxiliary shell for {}", atom.element))?;
                let shell = os_shell_from_normalized_ao(ContractedGaussian::new(
                    &atom.coord,
                    reference_angular,
                    &raw.exponents,
                    &raw.coefficients,
                ));
                if cartesian_components.len() != n_cart(shell.l) {
                    bail!("auxiliary shell component count is inconsistent with angular momentum");
                }
                shells.push(AuxiliaryShell {
                    first_function,
                    atom_index,
                    shell,
                });
                first_function += match representation {
                    RhfBasisRepresentation::Cartesian => n_cart(
                        shells
                            .last()
                            .expect("the auxiliary shell was just appended")
                            .shell
                            .l,
                    ),
                    RhfBasisRepresentation::Spherical => n_spherical(
                        shells
                            .last()
                            .expect("the auxiliary shell was just appended")
                            .shell
                            .l,
                    ),
                };
            }
        }
        if shells.is_empty() {
            bail!("RI auxiliary basis {basis_name} contains no molecular functions");
        }

        Ok(Self {
            name: basis_name.to_string(),
            role,
            representation,
            shells,
            number_of_functions: first_function,
        })
    }

    /// Overlap `<P|Q>` and kinetic `<P|-1/2 nabla^2|Q>` matrices of the
    /// auxiliary functions in their representation (Behemoth's normalized
    /// Cartesian components, then the real spherical transform per shell, the
    /// convention of the AO and three-index integrals). Used for the
    /// smoothness of the exchange charge `rho_x = sum_P d_P chi_P`
    /// (Heßelmann et al., JCP 127, 054102 (2007), Appendix).
    pub fn one_electron_matrices(&self) -> (Array2<f64>, Array2<f64>) {
        auxiliary_one_electron(&self.shells, self.representation, self.number_of_functions)
    }

    /// `V_P(r) = int chi_P(r') / |r - r'| dr'` of every auxiliary function at
    /// each point (bohr), `(points, functions)`: the potential of `rho = sum_P
    /// d_P chi_P` is `V d`.
    pub fn coulomb_potentials(&self, points: &[[f64; 3]]) -> Array2<f64> {
        auxiliary_coulomb_potentials(&self.shells, self.representation, self.number_of_functions, points)
    }

    /// `int chi_P(r) dr` of every auxiliary function, in function order; `None`
    /// for a Cartesian representation with d or higher shells (whose
    /// `x^2 + y^2 + z^2` components carry charge). Spherical functions with
    /// `l > 0` integrate to zero; an s function `sum_i c_i exp(-a_i r^2)`
    /// (normalized primitives folded into `c_i`) to `sum_i c_i (pi / a_i)^(3/2)`.
    pub fn charges(&self) -> Option<Vec<f64>> {
        if self.representation == RhfBasisRepresentation::Cartesian && self.shells.iter().any(|shell| shell.shell.l >= 2) {
            return None;
        }
        let mut charges = vec![0.0; self.number_of_functions];
        for shell in &self.shells {
            if shell.shell.l == 0 {
                let radial: f64 = shell
                    .shell
                    .expos
                    .iter()
                    .zip(&shell.shell.coefs)
                    .map(|(&exponent, &coefficient)| coefficient * (std::f64::consts::PI / exponent).powf(1.5))
                    .sum();
                charges[shell.first_function] = shell.shell.scale[0] * radial;
            }
        }
        Some(charges)
    }

    /// Basis-library name used to reproduce the calculation.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Declared fitting role.
    pub const fn role(&self) -> AuxiliaryBasisRole {
        self.role
    }

    /// Angular representation used for auxiliary shell components.
    pub const fn representation(&self) -> RhfBasisRepresentation {
        self.representation
    }

    /// Total number of auxiliary functions.
    pub const fn number_of_functions(&self) -> usize {
        self.number_of_functions
    }

    pub(crate) fn shells(&self) -> &[AuxiliaryShell] {
        &self.shells
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomwise_encoded_correlation_bases_load_in_geometry_order() {
        let molecule = Molecule::new(
            "3
water
O 0.0 0.0 0.0
H 0.0 0.0 0.95
H 0.89 0.0 -0.31
",
        );
        let basis = RiAuxiliaryBasis::load_correlation(
            &molecule,
            "atomwise:def2-svp-rifit|def2-sv(p)-rifit|def2-svp-rifit",
            RhfBasisRepresentation::Spherical,
        )
        .unwrap();
        assert!(basis.number_of_functions() > 0);
        assert_eq!(basis.shells().first().unwrap().atom_index, 0);
        assert_eq!(basis.shells().last().unwrap().atom_index, 2);
    }
}

/// Normalized Cartesian components of a list of auxiliary shells: (angular
/// tuple, exponents, coefficients, centre), in shell order.
type Component<'a> = ([isize; 3], &'a [f64], Vec<f64>, [f64; 3]);

fn cartesian_components(shells: &[AuxiliaryShell]) -> Vec<Component<'_>> {
    let mut components = Vec::new();
    for shell in shells {
        let l = shell.shell.l as isize;
        let mut index = 0;
        for lx in (0..=l).rev() {
            for ly in (0..=(l - lx)).rev() {
                let scale = shell.shell.scale[index];
                components.push(([lx, ly, l - lx - ly], &shell.shell.expos[..], shell.shell.coefs.iter().map(|c| c * scale).collect(), shell.shell.cent));
                index += 1;
            }
        }
    }
    components
}

/// The Cartesian-to-spherical transform `(functions, Cartesian components)`.
fn spherical_transform(shells: &[AuxiliaryShell], functions: usize, cartesians: usize) -> Array2<f64> {
    let mut transform = Array2::<f64>::zeros((functions, cartesians));
    let mut cartesian = 0usize;
    for shell in shells {
        let block = cartesian_to_spherical_transform(shell.shell.l);
        for spherical in 0..block.spherical_count() {
            for c in 0..block.cartesian_count() {
                transform[(shell.first_function + spherical, cartesian + c)] = block.coefficient(spherical, c);
            }
        }
        cartesian += block.cartesian_count();
    }
    transform
}

/// `V_P(r)` of a list of auxiliary shells (`RiAuxiliaryBasis::coulomb_potentials`).
pub(crate) fn auxiliary_coulomb_potentials(
    shells: &[AuxiliaryShell],
    representation: RhfBasisRepresentation,
    functions: usize,
    points: &[[f64; 3]],
) -> Array2<f64> {
    let components = cartesian_components(shells);
    let mut potentials = Array2::<f64>::zeros((points.len(), components.len()));
    // int g(r') / |r - r'| as the attraction <g | -Z/|r' - r| | 1> with Z = -1; the
    // constant 1 is an s Gaussian of vanishing exponent on the same centre.
    const FLAT: f64 = 1.0e-30;
    for (column, (l, exponents, coefficients, centre)) in components.iter().enumerate() {
        for (row, point) in points.iter().enumerate() {
            potentials[(row, column)] = exponents
                .iter()
                .zip(coefficients)
                .map(|(alpha, c)| c * nuclear_prim_gau_obara_saika(l, &[0, 0, 0], *alpha, FLAT, centre, centre, point, -1.0))
                .sum();
        }
    }
    if representation == RhfBasisRepresentation::Cartesian {
        return potentials;
    }
    potentials.dot(&spherical_transform(shells, functions, components.len()).t())
}

/// `(S, T)` of a list of auxiliary shells (`RiAuxiliaryBasis::one_electron_matrices`).
pub(crate) fn auxiliary_one_electron(shells: &[AuxiliaryShell], representation: RhfBasisRepresentation, functions: usize) -> (Array2<f64>, Array2<f64>) {
    let components = cartesian_components(shells);
    let n = components.len();
    let mut overlap = Array2::<f64>::zeros((n, n));
    let mut kinetic = Array2::<f64>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let (li, ei, ci, ai) = &components[i];
            let (lj, ej, cj, aj) = &components[j];
            let (mut s, mut t) = (0.0, 0.0);
            for (alpha, ca) in ei.iter().zip(ci) {
                for (beta, cb) in ej.iter().zip(cj) {
                    s += ca * cb * overlap_prim_gau_obara_saika_hybride(li, lj, *alpha, *beta, ai, aj);
                    t += ca * cb * kinetic_prim_gau_obara_saika_sym(li, lj, *alpha, *beta, ai, aj);
                }
            }
            overlap[(i, j)] = s;
            overlap[(j, i)] = s;
            kinetic[(i, j)] = t;
            kinetic[(j, i)] = t;
        }
    }
    if representation == RhfBasisRepresentation::Cartesian {
        return (overlap, kinetic);
    }
    let transform = spherical_transform(shells, functions, n);
    (transform.dot(&overlap).dot(&transform.t()), transform.dot(&kinetic).dot(&transform.t()))
}

#[cfg(test)]
mod one_electron_tests {
    use super::*;

    fn shell(l: usize, exponent: f64, centre: [f64; 3], first_function: usize) -> AuxiliaryShell {
        let angular = [l as isize, 0, 0];
        AuxiliaryShell { first_function, atom_index: 0, shell: os_shell_from_normalized_ao(ContractedGaussian::new(&centre, &angular, &[exponent], &[1.0])) }
    }

    #[test]
    fn normalized_spherical_functions_and_analytic_s_integrals() {
        let shells = vec![
            shell(0, 0.8, [0.0, 0.0, 0.0], 0),
            shell(0, 1.7, [0.0, 0.0, 1.3], 1),
            shell(1, 0.6, [0.4, -0.2, 0.9], 2),
            shell(2, 1.1, [0.0, 0.5, 0.0], 5),
            shell(3, 0.9, [-0.3, 0.0, 0.2], 10),
        ];
        let (s, t) = auxiliary_one_electron(&shells, RhfBasisRepresentation::Spherical, 17);
        for k in 0..17 {
            assert!((s[(k, k)] - 1.0).abs() < 1e-12, "S[{k},{k}] = {}", s[(k, k)]);
        }
        // Spherical components of one shell are orthonormal.
        for k in 2..5 { for m in 2..5 { if k != m { assert!(s[(k, m)].abs() < 1e-12); } } }
        for k in 5..10 { for m in 5..10 { if k != m { assert!(s[(k, m)].abs() < 1e-12); } } }
        let (a, b, r2) = (0.8_f64, 1.7_f64, 1.3_f64 * 1.3);
        let overlap = (2.0 * (a * b).sqrt() / (a + b)).powf(1.5) * (-a * b / (a + b) * r2).exp();
        assert!((s[(0, 1)] - overlap).abs() < 1e-12, "{} vs {overlap}", s[(0, 1)]);
        assert!((t[(0, 0)] - 1.5 * a).abs() < 1e-12, "T_ss = 3a/2: {}", t[(0, 0)]);
        // Kinetic energy of normalized real spherical l-shell: (2l + 3) a / 2.
        assert!((t[(2, 2)] - 2.5 * 0.6).abs() < 1e-12 && (t[(5, 5)] - 3.5 * 1.1).abs() < 1e-12 && (t[(10, 10)] - 4.5 * 0.9).abs() < 1e-12);
        let mu = a * b / (a + b);
        let kinetic = mu * (3.0 - 2.0 * mu * r2) * overlap;
        assert!((t[(0, 1)] - kinetic).abs() < 1e-12, "{} vs {kinetic}", t[(0, 1)]);
    }

    #[test]
    fn coulomb_potentials_of_s_and_p_functions() {
        let a = 0.8_f64;
        let shells = vec![shell(0, a, [0.0, 0.0, 0.0], 0), shell(1, 0.6, [0.0, 0.0, 0.0], 1)];
        let points = [[0.0, 0.0, 1.0e-9], [0.3, 0.0, 0.0], [0.0, 1.2, -0.7], [0.0, 0.0, 40.0]];
        let v = auxiliary_coulomb_potentials(&shells, RhfBasisRepresentation::Spherical, 4, &points);
        // Normalized s: (2a/pi)^(3/4) (pi/a)^(3/2) erf(sqrt(a) r) / r.
        let charge = (2.0 * a / std::f64::consts::PI).powf(0.75) * (std::f64::consts::PI / a).powf(1.5);
        // At the centre the limit 2 sqrt(a / pi); elsewhere numeric::erf (abs. error 1.5e-7).
        let centre = charge * 2.0 * (a / std::f64::consts::PI).sqrt();
        assert!((v[(0, 0)] - centre).abs() < 1e-12, "s at the centre: {} vs {centre}", v[(0, 0)]);
        for (row, point) in points.iter().enumerate().skip(1) {
            let r = (point[0] * point[0] + point[1] * point[1] + point[2] * point[2]).sqrt();
            let exact = charge * crate::numeric::erf::erf(a.sqrt() * r) / r;
            assert!((v[(row, 0)] - exact).abs() < 1e-6 * charge / r, "s at {point:?}: {} vs {exact}", v[(row, 0)]);
        }
        // A p shell has no charge; on a nodal plane of a component its potential vanishes.
        let total: f64 = (1..4).map(|k| v[(1, k)].abs()).sum::<f64>();
        assert!(total > 1e-6, "the p shell must see the point on the x axis");
        // Far along z only p_z is seen, as a dipole mu / r^2 with mu = N (pi/b)^(3/2) / (2b),
        // N = (2b/pi)^(3/4) (4b)^(1/2).
        let b = 0.6_f64;
        let mu = (2.0 * b / std::f64::consts::PI).powf(0.75) * (4.0 * b).sqrt() * (std::f64::consts::PI / b).powf(1.5) / (2.0 * b);
        let mut far: Vec<f64> = (1..4).map(|k| v[(3, k)].abs()).collect();
        far.sort_by(|x, y| y.partial_cmp(x).unwrap());
        assert!((far[0] - mu / 1600.0).abs() < 1e-12 && far[1] < 1e-14, "p far field {far:?} vs dipole {}", mu / 1600.0);
    }
}
