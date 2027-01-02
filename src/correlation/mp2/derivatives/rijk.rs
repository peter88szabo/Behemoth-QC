//! RI-JK orbital response for restricted and unrestricted PT2 Lagrangians.
//!
//! The JK fit and the perturbative fit describe different interactions.
//! A fitted SCF changes the orbitals even for conventional doubles,
//! whose interaction remains the bare Coulomb operator. Only the
//! full-range JK domain supplies a Hartree term.
//! Retain the same raw domain for the AO/CPKS and transition derivatives.

use super::{Mat, MemoryBudget, Molecule, Reference, RhfBasisRepresentation};
use crate::hamiltonian::hartree_fock::hessian::{
    operator::Kernel,
    rijk::{DensityWeight, Domain, Fitted, RawFit},
};
use crate::integrals::{
    hessian::correlated, range_separated::CoulombKernel,
    range_separated_factors::exchange_components, ri_auxiliary_basis::RiAuxiliaryBasis,
};
use anyhow::{ensure, Result};

/// One positive radial metric. Sign and exchange fraction enter only
/// after metric inversion, including for complementary short-range fits.
struct Part {
    raw: RawFit,
    kernel: CoulombKernel,
    exchange: f64,
}

/// Full-range fit plus optional complementary fitted exchange.
pub(crate) struct ReferenceFit {
    aux: RiAuxiliaryBasis,
    parts: Vec<Part>,
    pub bytes: usize,
}

impl ReferenceFit {
    /// Build the frozen central masks of the gradient and Hessian. The
    /// estimate includes the full raw rows and retained metric factors.
    /// The whitened factors are budgeted separately by Kernel::fitted.
    pub fn new(
        mol: &mut Molecule,
        r: &Reference,
        rep: RhfBasisRepresentation,
        name: &str,
        ax: f64,
        range: Option<CoulombKernel>,
        available: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(r.spins.len(), 1 | 2) && !r.common,
            "post-SCF RI-JK requires restricted or independent alpha/beta orbitals"
        );
        let (w, screened) = exchange_components(range.unwrap_or(CoulombKernel::Separated {
            omega: 0.,
            short_range: ax,
            long_range: ax,
        }))?;
        let aux = RiAuxiliaryBasis::load_coulomb_exchange(mol, name, rep)?;
        let n = r.nao() as u128;
        let m = aux.number_of_functions() as u128;
        let p = n * (n + 1) / 2;
        let count = 1 + u128::from(screened.is_some());
        let bytes = 8 * count * (p * m + 4 * m * m + p);
        ensure!(
            bytes + 8 * (3 * p * m + 12 * m * m) < available as u128,
            "insufficient memory for the post-SCF RI-JK reference and metric workspace"
        );
        let mut parts = Vec::new();
        for (exchange, kernel) in std::iter::once((w, CoulombKernel::Full)).chain(screened) {
            let raw = RawFit::build(mol, r, &aux, kernel, screened.is_some(), available)?;
            parts.push(Part {
                raw,
                kernel,
                exchange,
            });
        }
        Ok(Self {
            aux,
            parts,
            bytes: bytes as usize,
        })
    }

    /// The first domain carries J and the full-range contribution to K.
    /// Every other domain is exchange only. Both roles use hartree units.
    pub fn domains(&self) -> impl Iterator<Item = (Domain<'_>, f64, bool)> {
        self.parts.iter().map(|p| {
            (
                p.raw.domain(&self.aux, p.kernel),
                p.exchange,
                p.kernel == CoulombKernel::Full,
            )
        })
    }

    /// CPKS and the transpose orbital solve must see the fitted operator
    /// even if a separate packed tensor was built for conventional PT2.
    pub fn kernel<'a>(
        &self,
        r: &Reference<'a>,
        resident: usize,
        budget: MemoryBudget,
    ) -> Result<Kernel<'a>> {
        let whiten = |p: &Part| {
            p.raw
                .metric
                .whiten_rows_owned(p.raw.raw.pair_matrix().to_owned())
        };
        let full = &self.parts[0];
        let screened = if let Some(part) = self.parts.get(1) {
            Some((part.exchange, whiten(part)?))
        } else {
            None
        };
        let fit = Fitted {
            factors: whiten(full)?,
            fraction: full.exchange,
            screened,
        };
        Kernel::fitted(r, fit, resident, budget)
    }

    /// Fixed-density differential of (P/2+D):G(P), with SCF density
    /// P and stationary correction D. A gradient only contracts the raw
    /// integral first derivatives. A Hessian also returns G_X(P),G_X(D).
    /// The explicit energy Hessian is in Eh/bohr², forces use the positive
    /// derivative sign. No D:G(D) or transition-density term is included.
    fn derivatives(
        &self,
        mol: &Molecule,
        r: &Reference,
        d: &[Mat],
        available: usize,
        gradient: &mut [[f64; 3]],
        second: bool,
    ) -> Result<correlated::Contraction> {
        let n = r.nao();
        let nc = if second { 3 * mol.atom.len() } else { 0 };
        let mut hessian = Mat::zeros((nc, nc));
        let ns = r.spins.len();
        ensure!(
            ns == d.len() && matches!(ns, 1 | 2),
            "invalid RI-JK PT2 spin blocks"
        );
        let mut first = vec![vec![Mat::zeros((n, n)); nc]; ns];
        let mut correction = first.clone();
        for (domain, k, include_j) in self.domains() {
            // P_s is the full SCF density, d_s its stationary correction.
            // For UHF, J acts on P_alpha + P_beta and K acts independently
            // on each spin. DensityWeight supplies -k/2 for spin-summed
            // RHF but -k for a unit-occupation spin. In particular, do not
            // differentiate two independent restricted Hartree energies.
            let channel = |s: usize| {
                let p = r.spins[s].density;
                [p, &d[s], p, p]
            };
            let mut add = |s: usize, [f, kd, _, _]: [Vec<Mat>; 4]| {
                for x in 0..nc {
                    first[s][x] += &f[x];
                    correction[s][x] += &kd[x];
                }
            };
            if ns == 1 {
                let weight = DensityWeight::new([channel(0)], true, false, k, include_j);
                // The occupied compression checks the full, doubly
                // occupied SCF projector, including frozen pairs.
                let co = r.spins[0].c.slice(ndarray::s![.., ..r.spins[0].occ]);
                let [out] = weight.fitted_with_occupied(
                    mol,
                    domain,
                    available,
                    gradient,
                    &mut hessian,
                    Some(co),
                )?;
                add(0, out);
            } else {
                let weight =
                    DensityWeight::new([channel(0), channel(1)], true, false, k, include_j);
                let [a, b] = weight.fitted(mol, domain, available, gradient, &mut hessian)?;
                add(0, a);
                add(1, b);
            }
        }
        Ok(correlated::Contraction {
            hessian,
            first,
            correction,
            pairs: None,
            exchange_pairs: None,
        })
    }

    /// Accumulate the reference-only terms, once, in Eh/bohr.
    pub(super) fn gradient(
        &self,
        mol: &Molecule,
        r: &Reference,
        d: &[Mat],
        available: usize,
        gradient: &mut [[f64; 3]],
    ) -> Result<()> {
        self.derivatives(mol, r, d, available, gradient, false)?;
        Ok(())
    }

    /// Add only the conventional pair-density contractions when a bare
    /// perturbation accompanies a fitted reference. Zero determinant and
    /// correction densities exclude exact JK from that four-centre pass.
    /// When both are fitted this stage never requests four-centre jets.
    pub(super) fn hessian(
        &self,
        mol: &mut Molecule,
        r: &Reference,
        d: &[Mat],
        rep: RhfBasisRepresentation,
        projection: Option<(&Mat, &Mat)>,
        budget: MemoryBudget,
        resident: usize,
    ) -> Result<correlated::Contraction> {
        let mut blocks = self.derivatives(
            mol,
            r,
            d,
            budget.remaining_after(resident),
            &mut vec![[0.; 3]; mol.atom.len()],
            true,
        )?;
        if let Some(pair) = projection {
            let zero = Mat::zeros((r.nao(), r.nao()));
            let exact = correlated::contract_exchange(
                mol,
                rep,
                [&zero],
                [&zero],
                0.,
                None,
                Some(pair),
                None,
                &r.l,
                budget,
                resident,
            )?;
            blocks.hessian += &exact.hessian;
            blocks.pairs = exact.pairs;
        }
        Ok(blocks)
    }
}
