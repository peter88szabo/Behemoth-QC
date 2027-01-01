//! Species radial data and its instantiation on a molecule.
//!
//! A [`SpeciesBasis`] is immutable, element-scoped, and shared between every
//! atom of that element. A [`NaoBasis`] places those shells on nuclei and fixes
//! the atomic-orbital ordering for the whole calculation.
//!
//! Orbital ordering is atom-major, then shell order within the species, then
//! the shell's component order from
//! [`crate::integrals::nao_engine::conventions`]. That is the same nesting
//! Behemoth's Gaussian reader uses, which is what lets the Gaussian backend act
//! as a direct numerical oracle.

use std::sync::Arc;

use anyhow::{bail, Result};

use super::conventions::{spherical_component_count, MAX_ANGULAR_MOMENTUM};
use super::radial::RadialSpline;

/// One radial function together with its angular momentum.
#[derive(Clone, Debug, PartialEq)]
pub struct NaoShell {
    /// Radial factor `u(r)`, shared by every component of the shell.
    pub radial: Arc<RadialSpline>,
    /// Human-readable role, for example `minimal` or `polarization`.
    pub label: String,
}

impl NaoShell {
    #[inline]
    pub fn angular_momentum(&self) -> usize {
        self.radial.angular_momentum()
    }

    #[inline]
    pub fn component_count(&self) -> usize {
        spherical_component_count(self.angular_momentum())
    }

    #[inline]
    pub fn r_cut(&self) -> f64 {
        self.radial.r_cut()
    }
}

/// All shells of one element.
#[derive(Clone, Debug)]
pub struct SpeciesBasis {
    pub element_z: u32,
    pub name: String,
    pub shells: Vec<NaoShell>,
}

impl SpeciesBasis {
    pub fn new(element_z: u32, name: impl Into<String>, shells: Vec<NaoShell>) -> Result<Self> {
        if shells.is_empty() {
            bail!("species basis for Z={element_z} contains no shells");
        }
        for shell in &shells {
            if shell.angular_momentum() > MAX_ANGULAR_MOMENTUM {
                bail!(
                    "shell with l={} exceeds the supported maximum {MAX_ANGULAR_MOMENTUM}",
                    shell.angular_momentum()
                );
            }
        }
        Ok(Self {
            element_z,
            name: name.into(),
            shells,
        })
    }

    /// Number of atomic orbitals one atom of this element contributes.
    pub fn orbital_count(&self) -> usize {
        self.shells.iter().map(NaoShell::component_count).sum()
    }

    /// Largest radial extent of any shell, used for neighbour lists.
    pub fn max_r_cut(&self) -> f64 {
        self.shells
            .iter()
            .map(NaoShell::r_cut)
            .fold(0.0_f64, f64::max)
    }
}

/// One shell placed on one nucleus.
#[derive(Clone, Debug, PartialEq)]
pub struct PlacedShell {
    pub atom_index: usize,
    pub center: [f64; 3],
    pub shell: NaoShell,
    /// Index of this shell's first atomic orbital in the molecular ordering.
    pub first_orbital: usize,
}

impl PlacedShell {
    #[inline]
    pub fn angular_momentum(&self) -> usize {
        self.shell.angular_momentum()
    }

    #[inline]
    pub fn component_count(&self) -> usize {
        self.shell.component_count()
    }

    #[inline]
    pub fn r_cut(&self) -> f64 {
        self.shell.r_cut()
    }

    /// Squared distance from the shell center to a point.
    #[inline]
    pub fn distance_squared_to(&self, point: [f64; 3]) -> f64 {
        let dx = point[0] - self.center[0];
        let dy = point[1] - self.center[1];
        let dz = point[2] - self.center[2];
        dx * dx + dy * dy + dz * dz
    }
}

/// A molecular NAO basis: shells placed on nuclei with a fixed AO ordering.
#[derive(Clone, Debug, PartialEq)]
pub struct NaoBasis {
    shells: Vec<PlacedShell>,
    orbital_count: usize,
    atom_of_orbital: Vec<usize>,
}

impl NaoBasis {
    /// Places one species basis per atom.
    ///
    /// `species` must have the same length as `centers`; sharing one `Arc`
    /// between atoms of the same element is the intended usage.
    pub fn new(centers: &[[f64; 3]], species: &[Arc<SpeciesBasis>]) -> Result<Self> {
        if centers.len() != species.len() {
            bail!(
                "{} centers but {} species definitions",
                centers.len(),
                species.len()
            );
        }
        if centers.is_empty() {
            bail!("an NAO basis needs at least one atom");
        }

        let mut shells = Vec::new();
        let mut atom_of_orbital = Vec::new();
        let mut orbital_count = 0usize;
        for (atom_index, (center, element)) in centers.iter().zip(species).enumerate() {
            for shell in &element.shells {
                let components = shell.component_count();
                shells.push(PlacedShell {
                    atom_index,
                    center: *center,
                    shell: shell.clone(),
                    first_orbital: orbital_count,
                });
                atom_of_orbital.extend(std::iter::repeat(atom_index).take(components));
                orbital_count += components;
            }
        }

        Ok(Self {
            shells,
            orbital_count,
            atom_of_orbital,
        })
    }

    #[inline]
    pub fn orbital_count(&self) -> usize {
        self.orbital_count
    }

    #[inline]
    pub fn shells(&self) -> &[PlacedShell] {
        &self.shells
    }

    #[inline]
    pub fn atom_of_orbital(&self) -> &[usize] {
        &self.atom_of_orbital
    }

    /// Shells whose support can reach a sphere of radius `radius` about
    /// `center`, ignoring any magnitude threshold.
    ///
    /// The test is exact: an orbital is strictly zero beyond its cutoff, so a
    /// shell excluded here cannot contribute at all.
    pub fn shells_reaching(&self, center: [f64; 3], radius: f64) -> Vec<usize> {
        self.shells
            .iter()
            .enumerate()
            .filter(|(_, shell)| {
                let reach = shell.r_cut() + radius;
                shell.distance_squared_to(center) <= reach * reach
            })
            .map(|(index, _)| index)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant_shell(angular_momentum: usize, r_cut: f64) -> NaoShell {
        let radii: Vec<f64> = (0..64)
            .map(|i| 1.0e-3 * (i as f64 * (r_cut / 1.0e-3).ln() / 63.0).exp())
            .collect();
        let u: Vec<f64> = radii
            .iter()
            .map(|&r| r.powi(angular_momentum as i32 + 1) * (-r).exp())
            .collect();
        NaoShell {
            radial: Arc::new(
                RadialSpline::from_samples(angular_momentum, radii, u, r_cut).unwrap(),
            ),
            label: "test".to_string(),
        }
    }

    fn species(z: u32, angular_momenta: &[usize], r_cut: f64) -> Arc<SpeciesBasis> {
        let shells = angular_momenta
            .iter()
            .map(|&l| constant_shell(l, r_cut))
            .collect();
        Arc::new(SpeciesBasis::new(z, "test", shells).unwrap())
    }

    #[test]
    fn orbital_count_sums_shell_components() {
        let carbon = species(6, &[0, 0, 1], 6.0);
        // s + s + p = 1 + 1 + 3
        assert_eq!(carbon.orbital_count(), 5);
    }

    #[test]
    fn molecular_ordering_is_atom_major_then_shell() {
        let hydrogen = species(1, &[0], 5.0);
        let carbon = species(6, &[0, 1], 6.0);
        let basis = NaoBasis::new(
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
            &[carbon.clone(), hydrogen.clone()],
        )
        .unwrap();

        // carbon s (1) + carbon p (3) + hydrogen s (1)
        assert_eq!(basis.orbital_count(), 5);
        assert_eq!(basis.atom_of_orbital(), &[0, 0, 0, 0, 1]);
        assert_eq!(basis.shells()[0].first_orbital, 0);
        assert_eq!(basis.shells()[1].first_orbital, 1);
        assert_eq!(basis.shells()[2].first_orbital, 4);
    }

    #[test]
    fn rejects_mismatched_centers_and_species() {
        let hydrogen = species(1, &[0], 5.0);
        assert!(NaoBasis::new(&[[0.0; 3], [0.0; 3]], &[hydrogen]).is_err());
    }

    #[test]
    fn support_test_excludes_unreachable_shells_exactly() {
        let compact = species(1, &[0], 1.0);
        let basis = NaoBasis::new(
            &[[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]],
            &[compact.clone(), compact],
        )
        .unwrap();

        // A tiny probe near the first atom cannot see the second shell.
        let reaching = basis.shells_reaching([0.0, 0.0, 0.0], 0.1);
        assert_eq!(reaching, vec![0]);

        // A probe midway sees neither, because both cutoffs are 1 bohr.
        assert!(basis.shells_reaching([0.0, 0.0, 5.0], 0.5).is_empty());

        // A large enough probe sees both.
        assert_eq!(basis.shells_reaching([0.0, 0.0, 5.0], 5.0).len(), 2);
    }
}
