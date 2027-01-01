//! Keep spin-resolved orbital metadata attached to the AO populations.
//! The spectrum of an unrestricted alpha Fock matrix is not a set of
//! common spatial levels for both determinants.

use super::PopulationAnalysisInput;
use crate::reference::{OrbitalReference, SpinOrbitalBlock, SpinTreatment};
use ndarray::Array2;
use std::fmt::{Display, Formatter, Result as FmtResult};

/// Occupations in electrons (at most one per spin orbital). Energies
/// retain the same orbital order in Hartree and can be absent, e.g. ROHF.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinSpectrum {
    pub occupations: Vec<f64>,
    pub energies: Option<Vec<f64>>,
}

impl SpinSpectrum {
    /// Copy the validated numbers, including any fractional occupation or
    /// non-Aufbau ordering, without retaining the solver's AO matrices.
    fn from_block(block: &SpinOrbitalBlock<'_>) -> Self {
        Self {
            occupations: block.occupations.to_vec(),
            energies: block.orbital_energies.map(<[f64]>::to_vec),
        }
    }

    /// Missing orbital energies are never represented by a numerical zero.
    fn energy(&self, index: usize) -> String {
        self.energies
            .as_ref()
            .and_then(|v| v.get(index))
            .map_or_else(|| "n/a".into(), |e| format!("{e:.8}"))
    }
}

/// A common-orbital ROHF reference has one spatial index and two
/// occupations. For UHF/UKS the indices in the two blocks are independent.
#[derive(Clone, Debug, PartialEq)]
pub struct PopulationOrbitals {
    pub spin_treatment: SpinTreatment,
    pub alpha: SpinSpectrum,
    pub beta: SpinSpectrum,
}

impl PopulationOrbitals {
    /// Legacy spatial occupations are available only for common orbitals.
    /// A single HOMO divider additionally needs a sorted common spectrum,
    /// integer occupations and a contiguous occupied prefix.
    pub(super) fn spatial(&self) -> (Vec<f64>, Option<usize>) {
        if self.spin_treatment == SpinTreatment::Unrestricted {
            return (Vec::new(), None);
        }
        let occ: Vec<_> = self
            .alpha
            .occupations
            .iter()
            .zip(&self.beta.occupations)
            .map(|(a, b)| a + b)
            .collect();
        let occupied = occ.iter().take_while(|&&v| v > 0.).count();
        let ordered = self.alpha.energies == self.beta.energies
            && self
                .alpha
                .energies
                .as_ref()
                .is_some_and(|e| e.windows(2).all(|w| w[0] <= w[1]));
        let integral = self
            .alpha
            .occupations
            .iter()
            .chain(&self.beta.occupations)
            .all(|&x| x == 0. || x == 1.);
        let homo =
            (ordered && integral && occupied > 0 && occ[occupied..].iter().all(|&o| o == 0.))
                .then_some(occupied);
        (occ, homo)
    }
}

impl Display for PopulationOrbitals {
    /// Use the reference's actual spin convention. No orbital level
    /// can be deduced from sorted natural occupation numbers.
    fn fmt(&self, out: &mut Formatter<'_>) -> FmtResult {
        if self.spin_treatment == SpinTreatment::Unrestricted {
            for (spin, block) in [("Alpha", &self.alpha), ("Beta", &self.beta)] {
                writeln!(out, "--- {spin} orbitals ---")?;
                writeln!(out, "  MO   Occupation       Energy (Eh)")?;
                for (i, &occ) in block.occupations.iter().enumerate() {
                    writeln!(out, "{:>4} {:>12.8} {:>17}", i + 1, occ, block.energy(i))?;
                }
            }
        } else {
            writeln!(out, "--- Common spatial orbitals ---")?;
            writeln!(
                out,
                "  MO        Alpha         Beta        Total    Alpha E (Eh)     Beta E (Eh)"
            )?;
            for (i, (&a, &b)) in self
                .alpha
                .occupations
                .iter()
                .zip(&self.beta.occupations)
                .enumerate()
            {
                writeln!(
                    out,
                    "{:>4} {:>12.8} {:>12.8} {:>12.8} {:>15} {:>15}",
                    i + 1,
                    a,
                    b,
                    a + b,
                    self.alpha.energy(i),
                    self.beta.energy(i)
                )?;
            }
        }
        Ok(())
    }
}

/// Owned input for a validated reference. Existing raw AO input literals
/// stay usable. They lack the columns and occupations needed for a spin
/// assignment. The read-only view keeps these densities and tables paired.
#[derive(Clone, Debug)]
pub struct ReferencePopulationInput {
    density: PopulationAnalysisInput,
    orbitals: PopulationOrbitals,
}

impl ReferencePopulationInput {
    /// The caller has validated the spin blocks against these AO densities.
    pub(super) fn new(density: PopulationAnalysisInput, reference: &OrbitalReference<'_>) -> Self {
        Self {
            density,
            orbitals: PopulationOrbitals {
                spin_treatment: reference.spin_treatment,
                alpha: SpinSpectrum::from_block(&reference.alpha),
                beta: SpinSpectrum::from_block(&reference.beta),
            },
        }
    }

    /// Attach the three AO position matrices in bohr without losing the
    /// original spin spectra, as needed by the CLI and per-frame properties.
    pub fn with_dipole_matrices(mut self, matrices: [Array2<f64>; 3]) -> Self {
        self.density = self.density.with_dipole_matrices(matrices);
        self
    }
}

impl std::ops::Deref for ReferencePopulationInput {
    type Target = PopulationAnalysisInput;
    /// Read the original AO metadata without copying the density.
    fn deref(&self) -> &Self::Target {
        &self.density
    }
}

/// Both raw AO input and a reference with verified spin spectra can
/// feed the same population reductions. Bare AO data carry no assignment.
pub trait PopulationSource {
    /// AO densities, overlap, atoms and optional dipole integrals.
    fn density_input(&self) -> &PopulationAnalysisInput;
    /// A validated pair of spin spectra, when supplied with the density.
    fn orbital_data(&self) -> Option<&PopulationOrbitals> {
        None
    }
}

impl PopulationSource for PopulationAnalysisInput {
    fn density_input(&self) -> &PopulationAnalysisInput {
        self
    }
}

impl PopulationSource for ReferencePopulationInput {
    fn density_input(&self) -> &PopulationAnalysisInput {
        &self.density
    }
    fn orbital_data(&self) -> Option<&PopulationOrbitals> {
        Some(&self.orbitals)
    }
}
