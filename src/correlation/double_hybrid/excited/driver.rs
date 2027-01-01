//! One determinant and one parent diagonalization for a given spin.
//! All occupied orbitals enter the hybrid determinant.
use super::super::{driver, functional::Semilocal};
use super::{
    pairs::{Graph, IntegralData},
    parent::{Roots, Space},
    DoubleHybridMethod, Mat, Options, Spin, State,
};
use crate::{
    correlation::{
        cc2::driver::{exact, exact_packed, ov_rows, pairs, Fit},
        dft::{hessian::Pt2Grid, DftTwoElectronMode, RksOptions, RksResult},
        mp2::derivatives::rijk::ReferenceFit,
    },
    dispersion::{evaluate_molecular_corrections, MolecularCorrectionResult},
    hamiltonian::hartree_fock::hessian::Reference,
    integrals::molecular_spherical_basis::MolecularSphericalBasis,
    integrals::ri_auxiliary_basis::RiAuxiliaryBasis,
    molecule::Molecule,
    numeric::memory::{packed_eri_bytes, MemoryBudget},
};
use anyhow::{ensure, Context, Result};

/// The only SCF calculation. As in the ground-state double hybrid, exclude
/// geometry-only corrections from the variational reference and apply them
/// once to the final surface. Retain packed AO integrals only when
/// required by the parent or by a conventional perturbation.
pub(super) struct ReferenceData {
    pub ks: RksResult,
    /// Resolve the perturbative domain before choosing AO storage.
    pair_auxiliary: Option<String>,
    /// Optional conventional perturbation after fitting only the KS part.
    pairs: Option<crate::molecule_integrals::PackedAoEri>,
    pub scf: RksOptions,
    pub geometry: MolecularCorrectionResult,
    pub method: DoubleHybridMethod,
}
impl ReferenceData {
    pub fn new(
        mol: &mut Molecule,
        method: DoubleHybridMethod,
        scf: &RksOptions,
        opt: &Options,
    ) -> Result<Self> {
        ensure!(
            mol.method.elec_field == [0.; 3]
                && mol.method.coulomb_embedding.is_none()
                && mol.method.polarizable_continuum.is_none(),
            "TD double hybrids require an isolated, field-free molecule"
        );
        let (mut scf, corrections) = driver::settings(method, scf, &opt.pairs)?;
        scf.use_integral_direct_fock = false;
        scf.direct_fock_when_memory_is_short = false;
        for t in [
            scf.energy_tolerance,
            scf.density_tolerance,
            scf.orbital_gradient_tolerance,
        ] {
            ensure!(
                t.is_finite() && t > 0.,
                "invalid TD double-hybrid reference tolerance"
            );
        }
        scf.energy_tolerance = scf.energy_tolerance.min(1e-11);
        scf.density_tolerance = scf.density_tolerance.min(1e-10);
        scf.orbital_gradient_tolerance = scf.orbital_gradient_tolerance.min(1e-9);
        let pair_auxiliary =
            super::super::fitting::for_molecule(mol, opt.pair_auxiliary.as_deref())?;
        let ks = driver::rks(mol, method, &scf)?;
        let pairs = driver::pair_tensor(mol, &ks, &scf, pair_auxiliary.as_deref())?;
        let geometry = evaluate_molecular_corrections(mol, &corrections)?;
        Ok(Self {
            ks,
            pair_auxiliary,
            pairs,
            scf,
            geometry,
            method,
        })
    }
}

/// One parent diagonalization and one reusable pair graph per spin sector.
struct Surface {
    roots: Roots,
    pub graph: Graph,
    pub frozen: usize,
    pub coefficients: [[f64; 2]; 3],
}

/// Estimate peak bytes for a spectrum before the large MO transforms.
/// Conventional pairs require a four-index transform. Independent RI fits
/// replace the pair and hybrid blocks, leaving the dense Casida pencil.
fn storage(
    mol: &Molecule,
    r: &Reference,
    o: &RksOptions,
    grid: &Pt2Grid,
    s: Space,
    budget: MemoryBudget,
    aux: Option<&RiAuxiliaryBasis>,
    separated: bool,
    jk: Option<&ReferenceFit>,
) -> Result<usize> {
    let n = r.nao() as u128;
    let m = s.len() as u128;
    let c = if o.basis_representation
        == crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Spherical
    {
        MolecularSphericalBasis::new(mol).cartesian_count() as u128
    } else {
        n
    };
    let p = c * (c + 1) / 2;
    let k = aux.map_or(0, |x| x.number_of_functions() as u128);
    // A fitted pair graph carries auxiliary columns in place of
    // the occupied-virtual spectator index. The dense state spaces
    // themselves still require m² storage, even with both fits.
    let length = if k == 0 { m } else { k };
    let packed = jk.is_none() || aux.is_none();
    let panels = 6 * n * n * length + 50 * m * m + 8 * n * n;
    let ri = 16 * p * k + 12 * k * k;
    let extra = if separated && jk.is_none() { p * p } else { 0 };
    let fitted = jk.map_or(0, |jk| {
        jk.domains()
            .map(|(domain, _, _)| {
                let l = domain.metric.dimension() as u128;
                8 * p * l + 8 * l * l
            })
            .sum::<u128>()
    });
    let count = (if packed { 4 * n.pow(4) } else { 0 }) + 32 * m * m + panels + ri + extra + fitted;
    let bytes = r.retained_bytes as u128
        + grid.transition_storage(n, m)
        + jk.map_or(0, |d| d.bytes as u128)
        + if packed {
            packed_eri_bytes(n as usize).context("AO integral dimensions overflow")? as u128
        } else {
            0
        }
        + 8 * count;
    ensure!(
        bytes < budget.max_bytes() as u128,
        "dense TD double-hybrid spectrum estimate {:.1} MiB exceeds max_memory_mb={}",
        bytes as f64 / 1048576.,
        o.max_memory_mb
    );
    Ok(bytes as usize)
}

impl Surface {
    /// Assemble the same hybrid pencil for all requested roots. There
    /// is no doubles denominator in the parent state equation.
    pub fn new(mol: &mut Molecule, reference: &ReferenceData, opt: &Options) -> Result<Self> {
        let ReferenceData {
            ks, scf, method, ..
        } = reference;
        let method = *method;
        let budget = MemoryBudget::from_megabytes(scf.max_memory_mb)?;
        let ax = method.exact_exchange();
        let o = ks.occupied_orbitals;
        let frozen = opt.pairs.frozen_core.frozen_occupied(mol, o)?;
        let n = ks.orbital_energies.len();
        ensure!(
            o > frozen && o < n,
            "TD double hybrids require active occupied and virtual orbitals"
        );
        let (mut r, grid) = Pt2Grid::restricted(
            mol,
            scf,
            ks,
            &Semilocal::new(method)?,
            ax,
            method.range_separation(),
            method.gga_derivatives(false)?,
            false,
        )?;
        let s = Space {
            o,
            v: n - o,
            spin: opt.spin,
            tda: opt.tda,
            exchange: ax,
        };
        let aux = reference
            .pair_auxiliary
            .as_deref()
            .map(|name| RiAuxiliaryBasis::load_correlation(mol, name, scf.basis_representation))
            .transpose()?;
        let range = method.range_separation();
        if let Some(pairs) = &reference.pairs {
            r.packed = Some(pairs);
        }
        let jk = match &scf.two_electron_mode {
            DftTwoElectronMode::Rijk(fit) => Some(ReferenceFit::new(
                mol,
                &r,
                scf.basis_representation,
                &fit.auxiliary_basis_name,
                ax,
                range,
                budget.remaining_after(r.retained_bytes),
            )?),
            DftTwoElectronMode::Exact => None,
        };
        let resident = storage(
            mol,
            &r,
            scf,
            &grid,
            s,
            budget,
            aux.as_ref(),
            range.is_some(),
            jk.as_ref(),
        )?;
        let coeff = opt.weights(method)?;
        let g = (jk.is_none() || aux.is_none())
            .then(|| exact(&r, 0, budget))
            .transpose()?;
        let fit = aux.map(|basis| Fit::new(mol, &r, basis)).transpose()?;
        let legs = fit
            .as_ref()
            .map(|ri| ri.ov_legs(&pairs(frozen, n), &ov_rows(o - frozen, n - o)))
            .transpose()?;
        let integrals = match &legs {
            Some((a, b)) => IntegralData::Fitted(a, b),
            None => IntegralData::Conventional(g.as_ref().context("missing conventional doubles")?),
        };
        let graph = Graph::new(
            &ks.orbital_energies,
            o,
            frozen,
            integrals,
            opt.spin,
            opt.pairs.denominator_tolerance,
        )?;
        drop(legs);
        let k = grid.hybrid_transition(&r, opt.spin == Spin::Triplet)?;
        let f = Mat::from_diag(&ndarray::Array1::from_vec(ks.orbital_energies.clone()));
        // Build the Coulomb pair
        // graph before forming exchange. No part of MP2, U or T uses G_x.
        let exchange = range
            .filter(|_| jk.is_none())
            .map(|kernel| {
                crate::integrals::range_separated_molecular::build(
                    mol,
                    scf.basis_representation
                        == crate::hamiltonian::hartree_fock::RhfBasisRepresentation::Spherical,
                    kernel,
                    budget.remaining_after(resident),
                )
            })
            .transpose()?;
        let gx = exchange
            .as_ref()
            .map(|ao| exact_packed(&r, 0, budget, ao))
            .transpose()?;
        let (a, b) = if let Some(provider) = &jk {
            super::rijk::matrices(&r, s, provider, &f, &k)?
        } else {
            s.matrices(
                &f,
                g.as_ref().context("missing conventional TD parent")?,
                gx.as_ref(),
                Some(&k),
            )
        };
        drop(k);
        drop(gx);
        drop(g);
        let roots = Roots::new(&r.l, s, a, b, if opt.freeze_parent { frozen } else { 0 })?;
        Ok(Self {
            roots,
            graph,
            frozen,
            coefficients: coeff,
        })
    }

    /// Keep a one-based label on the parent. Never feed omega+delta into
    /// the pair resolvent or add a second ground MP2 subtraction.
    pub fn evaluate(
        &mut self,
        reference: &ReferenceData,
        opt: &Options,
        root: usize,
    ) -> Result<State> {
        ensure!(
            root > 0 && root <= self.roots.energies.len(),
            "TD double-hybrid root {root} outside 1..={}",
            self.roots.energies.len()
        );
        let i = root - 1;
        self.roots.check(i)?;
        let parent = self.roots.energies[i];
        let (x, y) = self
            .roots
            .space
            .xy(&self.roots.vectors.column(i).to_owned());
        let b = opt.amplitudes.project(&x, &y);
        let ([ground_pairs, direct, indirect], min_shifted_denominator) =
            self.graph.evaluate(&b, parent, opt.amplitudes)?;
        let coefficients = self.coefficients;
        let weight = |i: usize, terms: [f64; 2]| {
            coefficients[i][0] * terms[0] + coefficients[i][1] * terms[1]
        };
        let ground =
            reference.ks.total_energy + reference.geometry.energy + weight(0, ground_pairs);
        let excitation = parent + weight(1, direct) + weight(2, indirect);
        let total = ground + excitation;
        ensure!(total.is_finite(), "nonfinite TD double-hybrid total energy");
        Ok(State {
            root,
            reference: reference.ks.total_energy,
            geometry: reference.geometry.energy,
            parent,
            ground_pairs,
            direct,
            indirect,
            coefficients,
            ground,
            excitation,
            total,
            frozen_occupied: self.frozen,
            min_denominator: self.graph.min_denominator(),
            min_shifted_denominator,
            nearest_parent: self
                .roots
                .energies
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, w)| (w - parent).abs())
                .reduce(f64::min),
            x,
            y,
        })
    }
}

/// Compute n vertical excitations in parent order with one reference.
/// Results and amplitudes use atomic units. This routine makes no derivative
/// calls. The dense restricted solver retains the complete parent space.
pub fn spectrum(
    mol: &mut Molecule,
    method: DoubleHybridMethod,
    scf: &RksOptions,
    opt: &Options,
    n: usize,
) -> Result<Vec<State>> {
    ensure!(n > 0, "request at least one TD double-hybrid root");
    let reference = ReferenceData::new(mol, method, scf, opt)?;
    let mut surface = Surface::new(mol, &reference, opt)?;
    ensure!(
        n <= surface.roots.energies.len(),
        "requested {n} roots in a space of {} configurations",
        surface.roots.energies.len()
    );
    (1..=n)
        .map(|i| surface.evaluate(&reference, opt, i))
        .collect()
}
