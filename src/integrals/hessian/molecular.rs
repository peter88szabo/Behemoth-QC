//! Explicit (fixed-density) Gaussian integral contribution to the SCF Hessian.
//!
//! For nuclear coordinates X,Y, overlap S, core Hamiltonian h, and
//! spin-summed energy-weighted density W, the returned terms are
//!
//! ```text
//!     E_NN^XY + Tr[P h^XY - W S^XY] + 1/2 sum_s Tr[P_s G_s^XY(P)].
//! ```
//!
//! P is the total density. For restricted orbitals we store a single P
//! and G = J(P) - a K(P)/2. Unrestricted orbitals give two blocks and
//! G_s = J(P_alpha + P_beta) - a K(P_s). A range-separated operator can
//! replace a/r12 in K. The overlap term uses W of the *whole* stationary
//! reference, including its XC potential. No orbital or grid response
//! is present. In particular these matrices alone are not normal modes.

use super::centers::IntegralDerivatives;
use super::direct;
use super::one_electron::{nuclear_repulsion, OneElectronPair};
use crate::hamiltonian::hartree_fock::RhfBasisRepresentation;
use crate::integrals::cartesian_to_spherical::n_spherical;
use crate::integrals::eri_mcmurchie::{ContractedGaussian, MAX_L};
use crate::integrals::eri_obara_saika::{dense, n_cart, n_cart_cum};
use crate::integrals::{
    ecp, molecular_spherical_basis::MolecularSphericalBasis, range_separated::CoulombKernel,
};
use crate::molecule::Molecule;
use crate::numeric::memory::{default_max_memory_mb, MemoryBudget};
use anyhow::{ensure, Result};
use ndarray::Array2;

/// Integral-only options. J always uses the bare Coulomb interaction.
/// The exchange kernel includes its exchange fraction, with no minus sign.
/// The binary-MB target covers the calculation's main arrays and scratch.
#[derive(Clone, Copy, Debug)]
pub struct IntegralHessianOptions {
    pub representation: RhfBasisRepresentation,
    pub exchange: CoulombKernel,
    pub max_memory_mb: usize,
}

impl IntegralHessianOptions {
    /// Set a constant fraction of Fock exchange. Use 0 for a pure DFT
    /// functional, 1 for HF. For range separation replace exchange with
    /// the specified short- and long-range kernel (omega in bohr^-1).
    pub fn new(representation: RhfBasisRepresentation, exact_exchange_fraction: f64) -> Self {
        Self {
            representation,
            exchange: CoulombKernel::Separated {
                omega: 0.,
                short_range: exact_exchange_fraction,
                long_range: exact_exchange_fraction,
            },
            max_memory_mb: default_max_memory_mb(),
        }
    }
}

/// AO first derivatives and density-contracted one-electron Hessians.
/// The coordinate index is always 3*atom+axis in input order. Matrix
/// elements use the requested normalized Cartesian or pure AO basis.
#[derive(Debug)]
pub struct OneElectronContribution {
    /// dS/dX in bohr^-1 for the overlap response and the orbital gauge.
    pub overlap_first: Vec<Array2<f64>>,
    /// dh/dX in hartree/bohr, including the moving potential centres.
    pub core_first: Vec<Array2<f64>>,
    /// Ionic repulsion Hessian in hartree/bohr², with effective charges.
    pub nuclear: Array2<f64>,
    /// Tr[P h^XY] in hartree/bohr², including any scalar ECP.
    pub core: Array2<f64>,
    /// -Tr[W S^XY] in hartree/bohr², including the Pulay minus sign.
    pub overlap: Array2<f64>,
}

/// Explicit contributions for one restricted or two unrestricted densities.
/// A caller doing CPKS can add `core_first[X]` and `two_electron_first[s][X]`
/// before adding the differentiated XC potential and overlap terms.
#[derive(Debug)]
pub struct IntegralHessian<const SPINS: usize> {
    pub one: OneElectronContribution,
    /// dG_s/dX with each AO density held fixed, hartree/bohr.
    pub two_electron_first: [Vec<Array2<f64>>; SPINS],
    /// Direct Coulomb energy contribution in hartree/bohr².
    pub coulomb: Array2<f64>,
    /// Exact-exchange contribution including sign and fraction, hartree/bohr².
    pub exchange: Array2<f64>,
}

impl<const SPINS: usize> IntegralHessian<SPINS> {
    /// Sum all explicit integral contributions once, in hartree/bohr².
    /// Additional orbital relaxation and XC terms belong to the SCF driver.
    pub fn explicit_hessian(&self) -> Array2<f64> {
        &self.one.nuclear + &self.one.core + &self.one.overlap + &self.coulomb + &self.exchange
    }
}

/// Validate the Gaussian basis before calling constructors that assume
/// complete, ordered Cartesian shells. Derive sizes from the live geometry,
/// never a potentially stale AO cache left by a previous displacement.
pub(super) fn dimensions(mol: &Molecule, rep: RhfBasisRepresentation) -> Result<(usize, usize)> {
    let (mut ncart, mut nao) = (0, 0);
    for atom in &mol.atom {
        ensure!(
            atom.coord.iter().all(|v| v.is_finite()),
            "non-finite coordinates in integral Hessian"
        );
        for s in &atom.basis.shells {
            ensure!(!s.exponents.is_empty() && s.exponents.len()==s.coefficients.len()
                && s.exponents.iter().all(|&a|a.is_finite() && a>0.) && s.coefficients.iter().all(|a|a.is_finite()),
                "integral Hessian requires positive finite exponents and matching finite coefficients");
            ensure!(
                !s.lshells.is_empty(),
                "empty Gaussian shell in integral Hessian"
            );
            let mut l = 0;
            for (i, powers) in s.lshells.iter().enumerate() {
                ensure!(
                    powers.iter().all(|&x| (0..=MAX_L as isize).contains(&x)),
                    "unsupported Gaussian powers {powers:?}"
                );
                let [x, y, z] = powers.map(|x| x as usize);
                if i == 0 {
                    l = x + y + z;
                }
                ensure!(
                    l <= MAX_L && x + y + z == l && dense(x, y, z) + n_cart(l) == n_cart_cum(l) + i,
                    "integral Hessian requires ordered Cartesian Gaussian shells"
                );
            }
            ensure!(
                s.lshells.len() == n_cart(l),
                "incomplete Cartesian shell l={l} in integral Hessian"
            );
            ncart += n_cart(l);
            nao += match rep {
                RhfBasisRepresentation::Cartesian => n_cart(l),
                RhfBasisRepresentation::Spherical => n_spherical(l),
            };
        }
    }
    ensure!(
        nao > 0,
        "integral Hessian requires a nonempty Gaussian AO basis"
    );
    Ok((nao, ncart))
}

/// Validate density weights before exploiting symmetry. Tiny differences
/// from a BLAS density build are harmless. A transition-density matrix
/// requires a different contraction and must not enter this path.
fn validate_weight(p: &Array2<f64>, n: usize, label: &str) -> Result<()> {
    ensure!(
        p.dim() == (n, n),
        "{label} shape {:?} does not match {n} AOs",
        p.dim()
    );
    for i in 0..n {
        for j in 0..=i {
            let a = p[(i, j)];
            let b = p[(j, i)];
            ensure!(
                a.is_finite()
                    && b.is_finite()
                    && (a - b).abs() <= 1.0e-10 * (1. + a.abs().max(b.abs())),
                "{label} must be finite and symmetric, mismatch at ({i},{j})"
            );
        }
    }
    Ok(())
}

/// Check the shared allocation *before* constructing transforms or AO planes.
/// The one-electron peak includes two dense ECP copies when applicable.
/// Folding and back-transform scratch are overestimated as full Cartesian
/// matrices. The direct driver adds its worker and pair costs separately.
fn shared_bytes(
    budget: MemoryBudget,
    n: usize,
    nc: usize,
    spins: usize,
    ecp: bool,
) -> Result<usize> {
    let n2 = (n as u128).pow(2);
    let q = nc as u128;
    let shared = 8 * (n2 * ((2 + spins as u128) * q + 8 + spins as u128) + 6 * q * q);
    let needed = shared + if ecp { 16 * n2 * q * q } else { 0 };
    ensure!(
        needed <= budget.max_bytes() as u128,
        "integral Hessian AO and operator buffers need {needed} bytes, above {} MiB",
        budget.max_memory_mb()
    );
    Ok(shared as usize)
}

/// The transform is constant in space-fixed real harmonics. Fold the
/// density only once, then transform just the final AO response matrices.
fn transform_planes(planes: &mut [Array2<f64>], basis: &MolecularSphericalBasis) -> Result<()> {
    for matrix in planes {
        *matrix = basis.transform_operator(matrix)?;
    }
    Ok(())
}

/// Add the gradient of one AO element to the lower triangle. Each
/// independent centre is relative to the final centre, so co-moving
/// contributions cancel before rounding. Mirror once after the AO loop.
fn add_first<const N: usize, const H: usize>(
    x: &IntegralDerivatives<N, H>,
    owners: &[usize],
    mu: usize,
    nu: usize,
    out: &mut [Array2<f64>],
) {
    let end = 3 * owners[N / 3];
    for i in 0..N {
        let start = 3 * owners[i / 3];
        if start != end {
            out[start + i % 3][(mu, nu)] += x.gradient[i];
            out[end + i % 3][(mu, nu)] -= x.gradient[i];
        }
    }
}

/// Iterate unique normalized Cartesian AO pairs. Every attraction term
/// carries three motion labels, including the nucleus in the operator.
/// Scatter the Hessian immediately at fixed P,W. This avoids one AO
/// matrix for every *pair* of nuclear coordinates.
fn one_cartesian(
    mol: &Molecule,
    p: &Array2<f64>,
    w: &Array2<f64>,
) -> Result<OneElectronContribution> {
    let n = p.nrows();
    let nc = 3 * mol.atom.len();
    let mut result = OneElectronContribution {
        nuclear: nuclear_repulsion(mol)?,
        core: Array2::zeros((nc, nc)),
        overlap: Array2::zeros((nc, nc)),
        overlap_first: vec![Array2::zeros((n, n)); nc],
        core_first: vec![Array2::zeros((n, n)); nc],
    };
    let mut ao = Vec::with_capacity(n);
    let mut nuclei = Vec::with_capacity(mol.atom.len());
    for (i, a) in mol.atom.iter().enumerate() {
        nuclei.push((a.coord, f64::from(a.effective_nuclear_charge())));
        for shell in &a.basis.shells {
            for l in &shell.lshells {
                ao.push((
                    i,
                    ContractedGaussian::new(&a.coord, l, &shell.exponents, &shell.coefficients),
                ));
            }
        }
    }
    let mut pair = OneElectronPair::default();
    for (mu, &(a, u)) in ao.iter().enumerate() {
        for (nu, &(b, v)) in ao[..=mu].iter().enumerate() {
            pair.evaluate(u, v, &nuclei);
            let mult = if mu == nu { 1. } else { 2. };
            let weight = mult * p[(mu, nu)];
            add_first(&pair.s, &[a, b], mu, nu, &mut result.overlap_first);
            add_first(&pair.t, &[a, b], mu, nu, &mut result.core_first);
            pair.s
                .scatter(&[a, b], -mult * w[(mu, nu)], &mut result.overlap);
            pair.t.scatter(&[a, b], weight, &mut result.core);
            for (c, x) in pair.v.iter().enumerate() {
                let owners = [a, b, c];
                add_first(x, &owners, mu, nu, &mut result.core_first);
                x.scatter(&owners, weight, &mut result.core);
            }
        }
    }
    for plane in result
        .overlap_first
        .iter_mut()
        .chain(&mut result.core_first)
    {
        for mu in 0..n {
            for nu in 0..mu {
                plane[(nu, mu)] = plane[(mu, nu)];
            }
        }
    }
    if mol.has_ecp() {
        // The scalar ECP engine handles all AO and projector centre motion.
        // Its public derivative order is Cartesian, coordinate-major.
        let first = ecp::derivative_matrices(mol)?;
        ensure!(
            first.len() == nc && first.iter().all(|x| x.dim() == p.dim()),
            "invalid ECP gradient dimensions"
        );
        for (h, ecp) in result.core_first.iter_mut().zip(first) {
            *h += &ecp;
        }
        let second = ecp::second_derivative_matrices(mol)?;
        ensure!(
            second.len() == nc * nc && second.iter().all(|x| x.dim() == p.dim()),
            "invalid ECP Hessian dimensions"
        );
        for (k, x) in second.iter().enumerate() {
            result.core[(k / nc, k % nc)] += p.iter().zip(x).map(|(a, b)| a * b).sum::<f64>();
        }
    }
    Ok(result)
}

/// Compute S^X, h^X and the contracted one-electron, overlap and nuclear
/// Hessians without running a conventional four-centre build. Pass the
/// total AO density and total energy-weighted density for either spin case.
/// Only the basis and memory options are used here.
pub fn one_electron_derivatives(
    mol: &Molecule,
    p: &Array2<f64>,
    w: &Array2<f64>,
    options: IntegralHessianOptions,
) -> Result<OneElectronContribution> {
    let (nao, ncart) = dimensions(mol, options.representation)?;
    validate_weight(p, nao, "total density")?;
    validate_weight(w, nao, "energy-weighted density")?;
    let budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
    shared_bytes(budget, ncart, 3 * mol.atom.len(), 0, mol.has_ecp())?;
    if options.representation == RhfBasisRepresentation::Cartesian {
        return one_cartesian(mol, p, w);
    }
    let basis = MolecularSphericalBasis::new(mol);
    let mut one = one_cartesian(
        mol,
        &basis.back_transform_density(p)?,
        &basis.back_transform_density(w)?,
    )?;
    transform_planes(&mut one.overlap_first, &basis)?;
    transform_planes(&mut one.core_first, &basis)?;
    Ok(one)
}

/// Restricted fixed-density integral Hessian. P and W are both spin-summed
/// (twice the occupied spatial-orbital sum). The AO order must match the
/// selected representation of the current Gaussian basis.
pub fn restricted_integral_derivatives(
    mol: &Molecule,
    p: &Array2<f64>,
    w: &Array2<f64>,
    options: IntegralHessianOptions,
) -> Result<IntegralHessian<1>> {
    assemble(mol, [p], w, options)
}

/// Unrestricted fixed-density integral Hessian. Supply separate alpha and
/// beta densities in that order. W is the sum of the two energy-weighted
/// densities. Pure Coulomb derivatives are shared between the spins.
pub fn unrestricted_integral_derivatives(
    mol: &Molecule,
    p: [&Array2<f64>; 2],
    w: &Array2<f64>,
    options: IntegralHessianOptions,
) -> Result<IntegralHessian<2>> {
    assemble(mol, p, w, options)
}

/// Use one normalized Cartesian density for all primitive recurrences and
/// fold it back only at the two-index AO boundary. Avoid transforming the
/// four-index derivative blocks or retaining independent shell results.
fn assemble<const S: usize>(
    mol: &Molecule,
    p: [&Array2<f64>; S],
    w: &Array2<f64>,
    options: IntegralHessianOptions,
) -> Result<IntegralHessian<S>> {
    options.exchange.validate()?;
    let budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
    let (nao, ncart) = dimensions(mol, options.representation)?;
    for density in p {
        validate_weight(density, nao, "density")?;
    }
    validate_weight(w, nao, "energy-weighted density")?;
    let shared = shared_bytes(budget, ncart, 3 * mol.atom.len(), S, mol.has_ecp())?;
    let basis = (options.representation == RhfBasisRepresentation::Spherical)
        .then(|| MolecularSphericalBasis::new(mol));
    let mut cart = Vec::new();
    let mut weights = p;
    let mut wcart = None;
    if let Some(b) = &basis {
        for density in p {
            cart.push(b.back_transform_density(density)?);
        }
        weights = std::array::from_fn(|s| &cart[s]);
        wcart = Some(b.back_transform_density(w)?);
    }
    let sum = if S == 2 {
        Some(weights[0] + weights[1])
    } else {
        None
    };
    let total = sum.as_ref().unwrap_or(weights[0]);
    let mut one = one_cartesian(mol, total, wcart.as_ref().unwrap_or(w))?;
    let mut two = direct::contract(mol, total, weights, options.exchange, budget, shared)?;
    if let Some(b) = &basis {
        transform_planes(&mut one.overlap_first, b)?;
        transform_planes(&mut one.core_first, b)?;
        for spin in &mut two.first {
            transform_planes(spin, b)?;
        }
    }
    Ok(IntegralHessian {
        one,
        two_electron_first: two.first,
        coulomb: two.coulomb,
        exchange: two.exchange,
    })
}
