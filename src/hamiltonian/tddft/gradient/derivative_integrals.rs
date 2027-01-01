//! Match each electronic derivative to its own two-electron integral model.
//!
//! In the TDDFT Lagrangian of Furche and Ahlrichs, JCP 117, 7433 (2002),
//! Eq. 25, the P.D terms come from the orbital gaps and the constraints on
//! the SCF determinant. They differentiate the SCF Fock operator. The terms
//! quadratic in X+Y or X-Y differentiate the excitation kernel. Their ERIs
//! may differ from the SCF ERIs, e.g. for fitted response on an exact RKS
//! determinant. The same split enters the Z vector, W and the relaxed dipole.

use anyhow::{bail, ensure, Context, Result};
use ndarray::Array2;

use super::super::integral_source::{PreparedIntegrals, ResponseIntegralSource};
use crate::correlation::dft::{DftTwoElectronMode, RksOptions};
use crate::hamiltonian::hartree_fock::{RhfBasisRepresentation, RhfEriAlgorithm};
use crate::integrals::ri_jk::{InCoreRiJk, REFERENCE_PAIR_CUTOFF};
use crate::integrals::ri_jk_gradient::ExchangeChannel;
use crate::integrals::ri_three_center::build_ri_orbital_pair_mask;
use crate::molecule::Molecule;
use crate::integrals::range_separated::CoulombKernel;
use crate::molecule_integrals::{CanonicalEriDerivativeDensity, PackedAoEri};

/// Prepare a separate SCF response operator only when its ERIs differ.
/// Exact references already retain their packed tensor. For density fitting,
/// compare auxiliary names and the actual orbital-pair mask. SCF screening
/// can discard pairs which the response intentionally retains. The fixed
/// mask is differentiated locally, as in the ground-state RI-JK force.
/// The separate legacy derivative-basis argument must identify the same
/// domain as the excitation. Exact response has no fitting domain.
pub(super) fn separate_reference<'a>(
    molecule: &Molecule,
    options: &RksOptions,
    packed: Option<&'a PackedAoEri>,
    source: &ResponseIntegralSource,
    response: &PreparedIntegrals<'_>,
    auxiliary_basis: &str,
) -> Result<Option<PreparedIntegrals<'a>>> {
    let (name, fit) = match (source, response) {
        (ResponseIntegralSource::Exact, PreparedIntegrals::Exact(_) | PreparedIntegrals::Separated { .. }) => {
            ensure!(
                matches!(options.two_electron_mode, DftTwoElectronMode::Exact),
                "exact response requires an exact SCF reference"
            );
            return Ok(None);
        }
        (
            ResponseIntegralSource::Fitted {
                auxiliary_basis: name,
            },
            PreparedIntegrals::Fitted(fit),
        ) => {
            ensure!(name.trim().eq_ignore_ascii_case(auxiliary_basis.trim()),
                "the gradient auxiliary basis '{auxiliary_basis}' differs from the response basis '{name}'");
            (name, fit)
        }
        _ => bail!("unsupported two-electron model for an excited-state derivative"),
    };
    match &options.two_electron_mode {
        DftTwoElectronMode::Exact => Ok(Some(PreparedIntegrals::Exact(
            packed.context("SCF orbital relaxation requires the retained exact AO integrals")?,
        ))),
        DftTwoElectronMode::Rijk(ri) => {
            if ri
                .auxiliary_basis_name
                .trim()
                .eq_ignore_ascii_case(name.trim())
                && build_ri_orbital_pair_mask(
                    molecule,
                    &fit.auxiliary_basis,
                    options.basis_representation,
                    REFERENCE_PAIR_CUTOFF,
                )?
                .is_none()
            {
                return Ok(None);
            }
            let reference = InCoreRiJk::with_memory_budget(
                molecule,
                &ri.auxiliary_basis_name,
                options.basis_representation,
                options.max_memory_mb,
            )?;
            Ok(Some(PreparedIntegrals::Fitted(Box::new(reference))))
        }
    }
}

/// Terms that use one integral model. Both kinds can be contracted in one
/// exchange pass for a common integral model. Keep the order deterministic.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Part {
    Both,
    Reference,
    Transition,
}

/// Signed channel weights multiply 1/2 J[M,M] and -a_x/2 K[M,M].
/// Each M is an AO density in the wavefunction representation.
pub(super) struct Terms {
    pub coulomb: Vec<(Array2<f64>, f64)>,
    pub exchange: Vec<ExchangeChannel>,
}

/// Integral providers are borrowed from the actual response and SCF models.
/// This keeps the geometry, three-center integrals and mask identical between
/// each kernel and its derivative, and avoids a second response fit.
#[derive(Clone, Copy)]
enum Provider<'a> {
    Fitted(&'a InCoreRiJk),
    Exact(&'a RksOptions),
    Separated(&'a RksOptions, CoulombKernel),
}

#[derive(Clone, Copy)]
pub(crate) struct DerivativeIntegrals<'a> {
    response: Provider<'a>,
    reference: Option<Provider<'a>>,
}

impl<'a> From<&'a InCoreRiJk> for DerivativeIntegrals<'a> {
    /// A shared fitting domain, also used by the low-level TDHF checks.
    fn from(common: &'a InCoreRiJk) -> Self {
        Self {
            response: Provider::Fitted(common),
            reference: None,
        }
    }
}

impl<'a> DerivativeIntegrals<'a> {
    /// Use the full Coulomb and weighted exchange operators shared by
    /// the determinant and response. The kernel's omega is in bohr^-1.
    pub(super) fn separated(options: &'a RksOptions, kernel: CoulombKernel) -> Self {
        Self { response: Provider::Separated(options, kernel), reference: None }
    }

    /// Both providers refer to one nuclear geometry and one AO ordering.
    pub(super) fn new(
        options: &'a RksOptions,
        response: &'a PreparedIntegrals<'_>,
        reference: Option<&'a PreparedIntegrals<'_>>,
    ) -> Result<Self> {
        let resolve = |source: &'a PreparedIntegrals<'_>| -> Result<Provider<'a>> {
            Ok(match source {
                PreparedIntegrals::Exact(_) => Provider::Exact(options),
                PreparedIntegrals::Fitted(ri) => Provider::Fitted(ri),
                PreparedIntegrals::Separated { .. } => {
                    bail!("weighted exchange gradients require a supplied radial kernel")
                }
            })
        };
        Ok(Self {
            response: resolve(response)?,
            reference: reference.map(resolve).transpose()?,
        })
    }

    /// Contract each group of two-particle terms once, in Eh/bohr. Keep
    /// separate RI passes serial since the gradient engines thread internally.
    pub(super) fn gradient(
        self,
        molecule: &Molecule,
        fraction: f64,
        terms: impl Fn(Part) -> Result<Terms>,
    ) -> Result<Vec<[f64; 3]>> {
        let Some(reference) = self.reference else {
            return self
                .response
                .contract(molecule, fraction, terms(Part::Both)?);
        };
        let mut result = reference.contract(molecule, fraction, terms(Part::Reference)?)?;
        let transition = self
            .response
            .contract(molecule, fraction, terms(Part::Transition)?)?;
        accumulate(&mut result, &transition, 1.0)?;
        Ok(result)
    }
}

/// Add a signed Cartesian gradient (Eh/bohr), with no silent truncation.
fn accumulate(total: &mut [[f64; 3]], part: &[[f64; 3]], weight: f64) -> Result<()> {
    ensure!(
        part.len() == total.len(),
        "two-electron gradient dimensions differ"
    );
    for (out, contribution) in total.iter_mut().zip(part) {
        for axis in 0..3 {
            out[axis] += weight * contribution[axis];
        }
    }
    Ok(())
}

impl Provider<'_> {
    /// The RI backend takes a single quadratic Coulomb density and an
    /// arbitrary list of independent signed exchange channels. The exact
    /// backend contracts the same terms with the canonical ERI derivative.
    fn contract(self, molecule: &Molecule, fraction: f64, terms: Terms) -> Result<Vec<[f64; 3]>> {
        match self {
            Self::Fitted(ri) => {
                let mut gradient = vec![[0.0; 3]; molecule.atom.len()];
                for (density, weight) in terms.coulomb {
                    let part = ri.channel_gradient(molecule, &density, Vec::new(), 0.0)?;
                    accumulate(&mut gradient, &part.total, weight)?;
                }
                if !terms.exchange.is_empty() {
                    let zero = Array2::zeros((ri.number_of_aos(), ri.number_of_aos()));
                    let part = ri.channel_gradient(molecule, &zero, terms.exchange, fraction)?;
                    accumulate(&mut gradient, &part.total, 1.0)?;
                }
                Ok(gradient)
            }
            Self::Exact(options) | Self::Separated(options, _) => {
                let mut density = DirectDifference::from_terms(terms, fraction)?;
                // There must be no residual full-range K in the Hartree pass.
                let screened = if let Self::Separated(_, kernel) = self {
                    let mut exchange = std::mem::take(&mut density.exchange);
                    if options.basis_representation == RhfBasisRepresentation::Spherical {
                        let map = crate::integrals::molecular_spherical_basis::MolecularSphericalBasis::new(molecule);
                        for (m, _) in &mut exchange {
                            *m = map.back_transform_density(m)?;
                        }
                    }
                    let n = molecule.ao_data_flat.len();
                    ensure!(exchange.iter().all(|(m, _)| m.dim() == (n, n)),
                        "invalid Cartesian density for range-separated exchange");
                    let weights = DirectDifference { coulomb: Vec::new(), exchange };
                    let bytes = crate::numeric::memory::MemoryBudget::from_megabytes(options.max_memory_mb)?.max_bytes() / 2;
                    Some(crate::integrals::range_separated_gradient::weighted(
                        molecule, kernel, bytes, |i,j,k,l| weights.canonical_coefficient(i,j,k,l),
                    )?)
                } else { None };
                let mut geometry = molecule.clone();
                let mut engine = match options.eri_algorithm {
                    RhfEriAlgorithm::ObaraSaika => geometry.prepare_obara_saika_integrals(
                        options.eri_screening_tolerance,
                        options.eri_shell_screening,
                    ),
                    RhfEriAlgorithm::HybridObaraSaika | RhfEriAlgorithm::McMurchieDavidson => {
                        geometry.prepare_hybrid_obara_saika_integrals(
                            options.eri_screening_tolerance,
                            options.eri_shell_screening,
                        )
                    }
                };
                let mut result = if options.basis_representation == RhfBasisRepresentation::Spherical {
                    engine.build_direct_two_electron_gradient_spherical_with_density(
                        &density,
                        molecule.atom.len(),
                    )
                } else {
                    engine.build_direct_two_electron_gradient_with_density(
                        &density,
                        molecule.atom.len(),
                    )
                }?;
                if let Some(part) = screened {
                    accumulate(&mut result, &part, 1.0)?;
                }
                Ok(result)
            }
        }
    }
}

/// Exact derivative coefficients are generated on demand. Only AO matrices
/// are stored. No four-index two-particle density is materialized.
struct DirectDifference {
    coulomb: Vec<(Array2<f64>, f64)>,
    exchange: Vec<(Array2<f64>, f64)>,
}

impl DirectDifference {
    /// Restore the density of each signed exchange channel once. Its weight
    /// includes the functional's dimensionless fraction of exact exchange.
    fn from_terms(terms: Terms, fraction: f64) -> Result<Self> {
        let n = terms
            .coulomb
            .first()
            .context("missing Coulomb derivative terms")?
            .0
            .nrows();
        ensure!(
            terms.coulomb.iter().all(|(m, _)| m.dim() == (n, n)),
            "inconsistent orbital dimensions in Coulomb terms"
        );
        let mut exchange = Vec::new();
        for ch in terms.exchange {
            let right = ch.right.as_ref().unwrap_or(&ch.left);
            ensure!(
                ch.left.nrows() == n && ch.left.dim() == right.dim(),
                "inconsistent orbital dimensions in exchange terms"
            );
            exchange.push((ch.left.dot(&right.t()), fraction * ch.weight));
        }
        Ok(Self {
            coulomb: terms.coulomb,
            exchange,
        })
    }
}

impl CanonicalEriDerivativeDensity for DirectDifference {
    /// Fold the eight permutations of (ij|kl) into its canonical coefficient.
    /// A symmetric Coulomb density contributes 4 M_ij M_kl. For exchange
    /// each of the two orderings occurs four times. Preserve the order of
    /// indices in the antisymmetric X-Y density. Equal indices or equal
    /// pairs halve the corresponding multiplicity. Screening uses only ERI
    /// bounds because the signed sum is not a single ground-state density.
    fn canonical_coefficient(&self, i: usize, j: usize, k: usize, l: usize) -> f64 {
        let mut c = 0.0;
        for (m, w) in &self.coulomb {
            c += 4.0 * w * m[(i, j)] * m[(k, l)];
        }
        for (m, w) in &self.exchange {
            c -= 2.0 * w * (m[(i, l)] * m[(k, j)] + m[(i, k)] * m[(l, j)]);
        }
        if i == j {
            c *= 0.5;
        }
        if k == l {
            c *= 0.5;
        }
        if i == k && j == l {
            c *= 0.5;
        }
        c
    }

    /// AO index pairs are supplied directly by both Cartesian and spherical
    /// integral engines, so precomputed packed offsets are unnecessary.
    fn canonical_coefficient_with_pair_indices(
        &self,
        _ab: usize,
        _cd: usize,
        i: usize,
        j: usize,
        k: usize,
        l: usize,
    ) -> f64 {
        self.canonical_coefficient(i, j, k, l)
    }
}
