//! Adapter for analytical molecular energy-and-gradient drivers.
//!
//! The optimizer works in Cartesian Bohr coordinates and must not know which
//! electronic-structure method supplies the energy and nuclear gradient. This
//! adapter owns a molecule and a method-specific evaluator closure. Results are
//! cached by geometry so an optimizer request for the energy followed by the
//! gradient cannot trigger two electronic-structure calculations.

use anyhow::{bail, Result};

use crate::molecule::Molecule;

use super::internal_coords::ConnectivityModel;
use super::traits::Objective;

const BOHR_TO_ANGSTROM: f64 = 0.529_177_210_903;

/// Generic optimizer objective backed by one combined analytical
/// energy-and-gradient calculation.
pub struct AnalyticGradientObjective<F>
where
    F: FnMut(&mut Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    molecule: Molecule,
    evaluator: F,
    cached_coordinates: Option<Vec<f64>>,
    cached_energy: f64,
    cached_gradient: Vec<f64>,
}

impl<F> AnalyticGradientObjective<F>
where
    F: FnMut(&mut Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    pub fn new(molecule: Molecule, evaluator: F) -> Self {
        Self {
            molecule,
            evaluator,
            cached_coordinates: None,
            cached_energy: 0.0,
            cached_gradient: Vec::new(),
        }
    }

    /// Initial Cartesian geometry in Bohr.
    pub fn x0(&self) -> Vec<f64> {
        self.molecule
            .xyz
            .iter()
            .flat_map(|coordinate| coordinate.iter().copied())
            .collect()
    }

    pub fn element_labels(&self) -> Vec<String> {
        self.molecule
            .atom
            .iter()
            .map(|atom| atom.element.clone())
            .collect()
    }

    pub fn masses_amu(&self) -> Vec<f64> {
        self.molecule.mass.clone()
    }

    /// Connectivity defaults used by the existing internal-coordinate
    /// optimizer: [`covalent_connectivity`] of the molecule.
    pub fn connectivity_model(&self) -> ConnectivityModel {
        covalent_connectivity(&self.molecule)
    }

    fn set_coordinates(&mut self, coordinates: &[f64]) -> Result<()> {
        let expected = 3 * self.molecule.natoms;
        if coordinates.len() != expected {
            bail!(
                "analytical-gradient objective received {} coordinates; expected {expected}",
                coordinates.len()
            );
        }
        if coordinates.iter().any(|value| !value.is_finite()) {
            bail!("analytical-gradient objective received a non-finite coordinate");
        }
        for (atom, coordinate) in self
            .molecule
            .atom
            .iter_mut()
            .zip(coordinates.chunks_exact(3))
        {
            atom.coord = [coordinate[0], coordinate[1], coordinate[2]];
        }
        for (target, coordinate) in self
            .molecule
            .xyz
            .iter_mut()
            .zip(coordinates.chunks_exact(3))
        {
            *target = [coordinate[0], coordinate[1], coordinate[2]];
        }
        Ok(())
    }

    fn evaluate(&mut self, coordinates: &[f64]) -> Result<()> {
        if self
            .cached_coordinates
            .as_deref()
            .is_some_and(|cached| cached == coordinates)
        {
            return Ok(());
        }
        self.set_coordinates(coordinates)?;
        let (energy, gradient) = (self.evaluator)(&mut self.molecule)?;
        if !energy.is_finite() {
            bail!("analytical-gradient objective returned a non-finite energy");
        }
        if gradient.len() != self.molecule.natoms {
            bail!(
                "analytical-gradient objective returned {} atomic gradients; expected {}",
                gradient.len(),
                self.molecule.natoms
            );
        }
        let flattened = gradient
            .into_iter()
            .flat_map(|atom| atom.into_iter())
            .collect::<Vec<_>>();
        if flattened.iter().any(|value| !value.is_finite()) {
            bail!("analytical-gradient objective returned a non-finite gradient");
        }
        self.cached_coordinates = Some(coordinates.to_vec());
        self.cached_energy = energy;
        self.cached_gradient = flattened;
        Ok(())
    }
}

/// The connectivity model of `molecule` from standard covalent radii (bohr),
/// shared by every AO geometry workflow, the energy-only rigid scan included.
/// Unknown elements use a conservative carbon-sized fallback.
pub fn covalent_connectivity(molecule: &Molecule) -> ConnectivityModel {
    ConnectivityModel {
        rcov_disp: molecule
            .atom
            .iter()
            .map(|atom| covalent_radius_bohr(&atom.element))
            .collect(),
        kcn: 7.5,
        // Standard covalent radii are smaller than the dispersion radii
        // used by the original optimizer adapter. This cutoff corresponds
        // to a practical bond threshold of about 1.48 times the summed
        // radii, retaining stretched bonds without joining ordinary
        // non-bonded contacts.
        facmin: 0.08,
    }
}

impl<F> Objective for AnalyticGradientObjective<F>
where
    F: FnMut(&mut Molecule) -> Result<(f64, Vec<[f64; 3]>)>,
{
    fn energy(&mut self, coordinates: &[f64]) -> Result<f64> {
        self.evaluate(coordinates)?;
        Ok(self.cached_energy)
    }

    fn gradient(&mut self, coordinates: &[f64], gradient: &mut [f64]) -> Result<()> {
        self.evaluate(coordinates)?;
        if gradient.len() != self.cached_gradient.len() {
            bail!(
                "analytical-gradient objective received a gradient buffer of length {}; expected {}",
                gradient.len(),
                self.cached_gradient.len()
            );
        }
        gradient.copy_from_slice(&self.cached_gradient);
        Ok(())
    }

    fn energy_gradient(&mut self, coordinates: &[f64], gradient: &mut [f64]) -> Result<f64> {
        self.gradient(coordinates, gradient)?;
        Ok(self.cached_energy)
    }
}

fn covalent_radius_bohr(element: &str) -> f64 {
    let angstrom = match element.to_ascii_uppercase().as_str() {
        "H" => 0.31,
        "HE" => 0.28,
        "LI" => 1.28,
        "BE" => 0.96,
        "B" => 0.84,
        "C" => 0.76,
        "N" => 0.71,
        "O" => 0.66,
        "F" => 0.57,
        "NE" => 0.58,
        "NA" => 1.66,
        "MG" => 1.41,
        "AL" => 1.21,
        "SI" => 1.11,
        "P" => 1.07,
        "S" => 1.05,
        "CL" => 1.02,
        "AR" => 1.06,
        "K" => 2.03,
        "CA" => 1.76,
        "BR" => 1.20,
        "KR" => 1.16,
        "I" => 1.39,
        "XE" => 1.40,
        _ => 0.77,
    };
    angstrom / BOHR_TO_ANGSTROM
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;

    use super::*;

    #[test]
    fn repeated_energy_and_gradient_requests_share_one_evaluation() {
        let molecule = Molecule::new(
            "2
cached objective
H 0 0 0
H 0 0 0.74
",
        );
        let evaluations = Rc::new(Cell::new(0));
        let counter = evaluations.clone();
        let mut objective = AnalyticGradientObjective::new(molecule, move |molecule| {
            counter.set(counter.get() + 1);
            let energy = molecule
                .xyz
                .iter()
                .flat_map(|coordinate| coordinate.iter())
                .map(|value| 0.5 * value * value)
                .sum();
            Ok((energy, molecule.xyz.clone()))
        });
        let coordinates = objective.x0();
        let mut gradient = vec![0.0; coordinates.len()];
        let energy = objective.energy(&coordinates).unwrap();
        let repeated = objective
            .energy_gradient(&coordinates, &mut gradient)
            .unwrap();
        assert_eq!(energy, repeated);
        assert_eq!(evaluations.get(), 1);
        assert_eq!(gradient, coordinates);
    }
}
