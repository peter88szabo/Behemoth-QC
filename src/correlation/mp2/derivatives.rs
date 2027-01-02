//! Analytical PT2 nuclear derivatives and mixed electric-field response.
//!
//! The stationary noncanonical doubles functional is common to RHF, UHF
//! and spin-scaled post-SCF corrections. It is evaluated at one geometry.
//! The numerical gradient stencil remains an independent validation route.
//!
//! Main references: Helgaker, Jørgensen & Handy, Theor. Chim. Acta 76,
//! 227 (1989), doi:10.1007/BF00532006, and Stanton, Gauss & Bartlett,
//! Chem. Phys. Lett. 195 (1992), doi:10.1016/0009-2614(92)86135-5.
//! See the separate amplitude, frozen-orbital and integral modules for the
//! conventions connecting these derivations to the AO contractions.

mod amplitudes;
mod assembly;
pub(crate) mod canonical;
mod first;
mod fit;
mod gradient;
mod orbitals;
mod pairs;
pub(crate) mod profile;
mod properties;
pub(crate) mod rijk;
#[cfg(all(test, feature = "libxc"))]
pub(crate) use orbitals::DirectXc;
pub(crate) use orbitals::Xc;
#[cfg(feature = "libxc")]
pub(crate) use orbitals::{Cubic, XcHessian};
pub use properties::{closed_shell_mp2_static_response, Mp2StaticResponse};
#[cfg(test)]
mod tests;

use super::Mp2Options;
use crate::correlation::{
    ri_mp2::RiMp2Options,
    ump2::{validate_occupations, UmpOptions},
};
use crate::hamiltonian::hartree_fock::{
    hessian::{operator::Kernel, CphfSolver, Reference},
    HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfOptions, RhfResult, UhfResult,
};
use crate::integrals::ri_auxiliary_basis::RiAuxiliaryBasis;
use crate::integrals::{
    molecular_spherical_basis::MolecularSphericalBasis, range_separated::CoulombKernel,
};
use crate::molecule::Molecule;
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use anyhow::{ensure, Result};
use ndarray::Array2;
use std::ops::Range;

type Mat = Array2<f64>;

/// A double-hybrid gradient has one orbital right-hand side. With the
/// restricted MO representation, each matrix-free XC application costs
/// O(ngrid * nrot), while building the dense XC kernel costs
/// O(ngrid * nrot^2). Keep a dense solve on small systems. Other spin
/// spaces use the general AO response and the usual CPHF crossover.
/// This is a choice of solver work, never an orbital selection threshold.
pub(crate) fn direct_xc_gradient(r: &Reference) -> bool {
    if r.spins.len() == 1 && r.spins[0].c.ncols() == r.nao() {
        r.nrot > 256
    } else {
        r.nrot > crate::hamiltonian::hartree_fock::hessian::solve::DENSE_ROTATION_LIMIT
    }
}

/// Spin-resolved PT2 energies, in hartree. For a scaled method each
/// component includes its coefficient. The reference contains the SCF
/// energy and any geometry-only correction already included in that energy.
#[derive(Clone, Copy, Debug)]
pub struct Pt2Energy {
    pub reference: f64,
    pub opposite_spin: f64,
    pub same_spin: f64,
    pub total: f64,
}

/// Positive derivatives dE/dR in Eh/bohr and relaxed *total* density
/// matrices in the original AO basis. RHF has one spin-summed matrix.
#[derive(Debug)]
pub struct Pt2Gradient {
    pub energy: Pt2Energy,
    pub gradient: Vec<[f64; 3]>,
    pub relaxed_density: Vec<Mat>,
    pub z_residual: f64,
}

/// Unprojected nuclear force constants (Eh/bohr²) and dipole response
/// (e bohr/bohr) from one relaxed surface. The coordinate index is
/// 3*atom+axis. No mass weighting or acoustic sum rule is imposed.
#[derive(Debug)]
pub struct Pt2Hessian {
    pub energy: Pt2Energy,
    pub hessian: Mat,
    pub dipole_derivatives: Mat,
    pub rotations: usize,
    pub solver: CphfSolver,
    pub maximum_residual: f64,
    pub z_residual: f64,
    pub translation_residual: f64,
    pub maximum_asymmetry: f64,
}

/// Fixed Hamiltonian choices. Scaling belongs to the PT2 numerator, while
/// ax belongs to the SCF exchange response on both sides of the Z solve.
pub(crate) struct Model {
    pub os: f64,
    pub ss: f64,
    pub ax: f64,
    /// Optional fixed-omega exchange in the determinant. The perturbative
    /// density and amplitude contractions always use the full Coulomb ERIs.
    pub range: Option<CoulombKernel>,
    pub tol: f64,
    pub memory: usize,
    pub frozen: Vec<Vec<usize>>,
    pub auxiliary: Option<String>,
    pub xc: Option<std::rc::Rc<dyn orbitals::Xc>>,
}

/// The active indices need not be contiguous. The canonical occupations
/// and energies used for the parent energy are checked before any integral
/// derivative is evaluated.
struct Spin {
    n: usize,
    o: usize,
    nv: usize,
    eps: Vec<f64>,
    frozen: Vec<usize>,
    active: Vec<usize>,
    start: usize,
}
impl Spin {
    /// Number of active particle-hole pairs for this spin.
    fn len(&self) -> usize {
        self.active.len() * self.nv
    }
    /// Slice of the joint spin-pair matrix, with virtual index fastest.
    fn range(&self) -> Range<usize> {
        self.start..self.start + self.len()
    }
}

/// Frobenius contraction. The layout of a transposed view must not
/// change how AO matrix indices are paired.
fn dot(a: &Mat, b: &Mat) -> f64 {
    debug_assert_eq!(a.dim(), b.dim());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Symmetric projection of a real two-index operator.
fn sym(a: &Mat) -> Mat {
    (a + &a.t()) * 0.5
}

/// The underlying reference must be canonical to the precision of the
/// converged Fock matrix. Within each occupied or virtual space the
/// *derivatives* are evaluated in the smooth noncanonical frame.
fn spaces(r: &Reference, model: &Model, energies: &[&[f64]]) -> Result<Vec<Spin>> {
    ensure!(
        model.frozen.len() == r.spins.len() && energies.len() == r.spins.len() && !r.common,
        "PT2 derivatives need a closed-shell or unrestricted canonical reference"
    );
    let mut start = 0;
    let mut out = Vec::new();
    for (k, s) in r.spins.iter().enumerate() {
        let n = r.nao();
        let o = s.occ;
        let mut frozen = model.frozen[k].clone();
        frozen.sort_unstable();
        ensure!(
            frozen.iter().all(|&i| i < o) && frozen.windows(2).all(|p| p[0] != p[1]),
            "invalid frozen PT2 orbital list"
        );
        let eps = energies[k].to_vec();
        ensure!(
            eps.len() == n
                && s.fock
                    .indexed_iter()
                    .all(|((i, j), v)| (v - if i == j { eps[i] } else { 0. }).abs() < 1.0e-5),
            "PT2 gradient and Hessian need converged canonical orbitals in spin channel {}",
            k + 1
        );
        let active = (0..o).filter(|i| !frozen.contains(i)).collect();
        let channel = Spin {
            n,
            o,
            nv: n - o,
            eps,
            frozen,
            active,
            start,
        };
        start += channel.len();
        out.push(channel);
    }
    Ok(out)
}

/// Number of f64 elements whose lifetime starts *after* the explicit
/// reference JK Hessian has returned. At most one unique doubles row per
/// nuclear perturbation, and in an RI calculation one metric derivative,
/// a second retained-space row for a truncated metric and its projector
/// terms. For rank k <= a, 2 k (a-k) <= a^2/2. Cartesian derivatives
/// of the correlation fit are distinct from the JK fit derivatives.
fn later_hessian_elements(nc: u128, m: u128, aux: Option<&RiAuxiliaryBasis>) -> u128 {
    let history = nc * m * (m + 1) / 2;
    history
        + aux.map_or(0, |fit| {
            let a = fit.number_of_functions() as u128;
            2 * nc * m * a + nc * a * a / 2
        })
}

/// Conservative in-core memory preflight, in bytes. In the exact Hessian
/// three derivative rows are stored for every pair and atom in that pair,
/// independent of the total number of nuclear coordinates. The history
/// contains one triangular doubles response per nuclear perturbation.
/// Field columns contract directly with those nuclear rows. Reserve the
/// integral engine and the existing dense or iterative CPHF solver.
fn storage(
    mol: &Molecule,
    r: &Reference,
    spins: &[Spin],
    o: &RhfOptions,
    hess: bool,
    budget: MemoryBudget,
    aux: Option<&RiAuxiliaryBasis>,
) -> Result<usize> {
    let n = r.nao() as u128;
    let c = if o.basis_representation == RhfBasisRepresentation::Spherical {
        MolecularSphericalBasis::new(mol).cartesian_count() as u128
    } else {
        n
    };
    let p = c * (c + 1) / 2;
    let m = spins.iter().map(Spin::len).sum::<usize>() as u128;
    let ns = spins.len() as u128;
    let q = if hess {
        (3 * mol.atom.len() + 3) as u128
    } else {
        0
    };
    let nc = q.saturating_sub(3);
    // Fitted nuclear derivatives act on a single auxiliary column per
    // worker. The property path still uses explicit packed AO panels.
    let ao_pair_panels = if hess && aux.is_some() {
        16 * rayon::current_num_threads() as u128 * ns * c * c
    } else {
        9 * p * m
    };
    let fixed = ao_pair_panels + 10 * m * m + ns * n * n * 48;
    let interaction = if let Some(aux) = aux {
        // Raw B, local centre rows, metric and projection work. Keep
        // the static-property reservation unchanged. The all-direction
        // histories are charged separately below.
        let a = aux.number_of_functions() as u128;
        let panels = if hess { 18 } else { 8 };
        10 * p * a + 20 * a * a + panels * m * a
    } else {
        2 * p * p + if hess { 3 * c * c * p } else { 0 }
    };
    let history = later_hessian_elements(nc, m, aux);
    let response = interaction + history + q * ns * 18 * c * c + 6 * q * q;
    // A borrowed packed tensor is still resident. Kernel::new only
    // charges for tensors it owns. Conventional PT2 also requires a
    // packed operator when UHF discarded the reference integrals.
    let packed = packed_eri_bytes(r.nao())
        .ok_or_else(|| anyhow::anyhow!("PT2 packed AO integral size overflow"))?
        as u128;
    let live = 8 * (fixed + response)
        + r.retained_bytes as u128
        + if r.packed.is_some() { packed } else { 0 };
    let peak = live
        + if r.packed.is_none() && aux.is_none() {
            packed
        } else {
            0
        };
    ensure!(
        peak < budget.max_bytes() as u128,
        "in-core PT2 derivative panels require at least {:.1} MiB, exceeding the {} MiB limit",
        peak as f64 / 1048576.,
        budget.max_memory_mb()
    );
    Ok(live as usize)
}

/// The stationary amplitudes, integral contractions and one-electron
/// adjoints shared by the nuclear gradient and Hessian paths.
struct State {
    jk: Option<rijk::ReferenceFit>,
    fit: Option<fit::Fit>,
    spins: Vec<Spin>,
    energy: Pt2Energy,
    doubles: amplitudes::Doubles,
    panels: Option<PairPanels>,
    adj: orbitals::Adjoint,
    total: Mat,
    weighted: Mat,
}

/// Explicit packed AO-pair by transition panels for conventional
/// integrals and static property contractions. RI Hessians instead
/// contract one auxiliary column at a time through the MO factors.
struct PairPanels {
    m: Mat,
    potential: Mat,
    pair_gradient: Mat,
}

/// Multiply the exact Coulomb pair operator by several columns. Blocks
/// bound the temporary unpacked triangle and enable contiguous GEMMs.
/// The input already contains the two permutations within each AO pair.
fn apply_pairs(
    r: &Reference,
    ops: &orbitals::Response,
    fit: Option<&fit::Fit>,
    x: &Mat,
) -> Result<Mat> {
    if x.is_empty() {
        return Ok(Mat::zeros(x.dim()));
    }
    if let Some(fit) = fit {
        return fit.apply(r, x);
    }
    let g = ops
        .kernel
        .packed()
        // The conventional perturbation can use an independent tensor
        // while the actual orbital kernel remains fitted.
        .or(r.packed)
        .ok_or_else(|| anyhow::anyhow!("conventional PT2 requires packed reference integrals"))?;
    apply_packed_pairs(r, g, x)
}

/// Act on unique AO products with a specified radial kernel. This is
/// also the derivative of the AO potential with respect to its MO legs.
fn apply_packed_pairs(
    r: &Reference,
    g: &crate::molecule_integrals::PackedAoEri,
    x: &Mat,
) -> Result<Mat> {
    ensure!(
        g.number_of_aos() == r.nao() && x.nrows() == r.nao() * (r.nao() + 1) / 2,
        "AO pair operator and density dimensions differ"
    );
    let np = x.nrows();
    let mut result = Mat::zeros(x.dim());
    for start in (0..np).step_by(192) {
        let size = (np - start).min(192);
        let slice = Mat::from_shape_fn((size, np), |(i, j)| g.get_pair(start + i, j));
        result
            .slice_mut(ndarray::s![start..start + size, ..])
            .assign(&r.l.matmul(&slice, x));
    }
    Ok(result)
}

/// Check the model, solve the adjoint, and back-transform each relaxed
/// one-particle block once. Rebuild conventional AO integrals for a UHF
/// reference that discarded them after SCF, using the same basis.
fn prepare<'a, 'b>(
    mol: &mut Molecule,
    r: &Reference<'a>,
    o: &RhfOptions,
    model: &'b Model,
    energies: &[&[f64]],
    hess: bool,
) -> Result<(State, orbitals::Response<'a, 'b>)> {
    prepare_with_reserve(mol, r, o, model, energies, hess, 0)
}

/// Include caller-owned property panels in the memory available to the
/// orbital solver. Nuclear derivatives already reserve their own arrays.
fn prepare_with_reserve<'a, 'b>(
    mol: &mut Molecule,
    r: &Reference<'a>,
    o: &RhfOptions,
    model: &'b Model,
    energies: &[&[f64]],
    hess: bool,
    reserve: usize,
) -> Result<(State, orbitals::Response<'a, 'b>)> {
    let Workspace {
        spins,
        aux,
        jk,
        mut ops,
    } = workspace(mol, r, o, model, energies, Work::Response { hess, reserve })?;
    let fit = aux.map(|a| fit::Fit::new(mol, r, a)).transpose()?;
    let (doubles, j, panels) = if let Some(fit) = fit
        .as_ref()
        .filter(|_| hess && spins.iter().any(|s| s.len() != 0))
    {
        // With T = M^t B and U = T V^+, G = T U^t. Project the
        // orbital adjoint of 2 B U^t H without materialising it.
        let x = first::Transform::new(r, &spins);
        let t = fit.transform(&x, &fit.b);
        let u = fit.metric.apply_inverse_right(&t)?;
        let g = sym(&r.l.matmul_views(t.view(), u.t()));
        let doubles = amplitudes::Doubles::new(&spins, model, &g)?;
        drop((t, g));
        let z = r.l.matmul(&doubles.h, &u);
        let j = x.pullback(&fit.b, z.t(), 2.);
        (doubles, j, None)
    } else {
        let m = pairs::products(r, &spins, None);
        let potential = apply_pairs(r, &ops, fit.as_ref(), &m)?;
        let g = if m.is_empty() {
            Mat::zeros((0, 0))
        } else {
            r.l.matmul_views(m.t(), potential.view())
        };
        let doubles = amplitudes::Doubles::new(&spins, model, &g)?;
        drop(g);
        let pair_gradient = if m.is_empty() {
            Mat::zeros(m.dim())
        } else {
            r.l.matmul(&potential, &doubles.h) * 2.
        };
        let j = pairs::pullback(r, &spins, &pair_gradient, None);
        (
            doubles,
            j,
            Some(PairPanels {
                m,
                potential,
                pair_gradient,
            }),
        )
    };
    let energy = Pt2Energy::new(r, &doubles);
    let q = doubles.densities(r, &spins);
    let adj = orbitals::relax(r, &spins, &mut ops, &j, q)?;
    let (total, weighted) = relaxed_totals(r, &adj);
    let state = State {
        jk,
        fit,
        spins,
        energy,
        doubles,
        panels,
        adj,
        total,
        weighted,
    };
    Ok((state, ops))
}

impl Pt2Energy {
    /// Both spin terms already include their functional-specific factors.
    fn new(r: &Reference, doubles: &amplitudes::Doubles) -> Self {
        Self {
            reference: r.energy,
            opposite_spin: doubles.os,
            same_spin: doubles.ss,
            total: r.energy + doubles.os + doubles.ss,
        }
    }
}

/// Spin-summed relaxed density and energy-weighted density for the
/// one-electron force. The overlap term uses the negative of the latter.
fn relaxed_totals(r: &Reference, adj: &orbitals::Adjoint) -> (Mat, Mat) {
    let mut total = Mat::zeros((r.nao(), r.nao()));
    let mut weighted = total.clone();
    for (k, s) in r.spins.iter().enumerate() {
        total += s.density;
        total += &adj.d[k];
        weighted += &orbitals::expand(r, k, &adj.w[k]);
    }
    (sym(&total), sym(&weighted))
}

/// Static properties need the same retained pair panels as the Hessian
/// even when there are no nuclear perturbations. Only first derivatives
/// can discard them before solving the orbital adjoint.
enum Work {
    Gradient,
    Response { hess: bool, reserve: usize },
}

/// The orbital response always follows the SCF Hamiltonian. Correlation
/// fitting is an independent choice and may use a different auxiliary set.
struct Workspace<'a, 'b> {
    spins: Vec<Spin>,
    aux: Option<RiAuxiliaryBasis>,
    jk: Option<rijk::ReferenceFit>,
    ops: orbitals::Response<'a, 'b>,
}

/// Check the total memory limit once, including borrowed arrays, before
/// constructing any large derivative integrals or response matrices.
fn workspace<'a, 'b>(
    mol: &mut Molecule,
    r: &Reference<'a>,
    o: &RhfOptions,
    model: &'b Model,
    energies: &[&[f64]],
    work: Work,
) -> Result<Workspace<'a, 'b>> {
    ensure!(
        mol.method.elec_field == [0.; 3]
            && mol.method.coulomb_embedding.is_none()
            && mol.method.polarizable_continuum.is_none(),
        "PT2 derivatives need a field-free, unembedded reference"
    );
    // The UHF fit affects the reference and both response spin channels.
    // It never replaces the independent fit for the pair interaction.
    ensure!(
        matches!(o.two_electron_mode, HartreeFockTwoElectronMode::Exact)
            || (!r.common && (r.spins.len() == 1 || (r.spins.len() == 2 && model.xc.is_none()))),
        "PT2 derivatives with fitted JK require a restricted reference or UHF"
    );
    ensure!(
        model.tol > 0. && model.tol.is_finite() && model.os.is_finite() && model.ss.is_finite(),
        "invalid spin scaling or denominator tolerance for PT2 derivatives"
    );
    let spins = spaces(r, model, energies)?;
    let budget = MemoryBudget::from_megabytes(model.memory.min(o.max_memory_mb))?;
    let aux = model
        .auxiliary
        .as_deref()
        .map(|name| RiAuxiliaryBasis::load_correlation(mol, name, o.basis_representation))
        .transpose()?;
    let resident = match work {
        Work::Gradient => first::storage(mol, r, &spins, o, budget, aux.as_ref())?,
        Work::Response { hess, reserve } => storage(mol, r, &spins, o, hess, budget, aux.as_ref())?
            .checked_add(reserve)
            .ok_or_else(|| anyhow::anyhow!("PT2 response memory overflow"))?,
    };
    ensure!(
        resident < budget.max_bytes(),
        "PT2 plus static response panels need at least {:.1} MiB, exceeding the {} MiB limit",
        resident as f64 / 1048576.,
        budget.max_memory_mb()
    );
    let mut opts = o.clone();
    opts.use_integral_direct_fock = false;
    let (mut kernel, jk) = match &o.two_electron_mode {
        HartreeFockTwoElectronMode::Rijk(fit) => {
            let jk = rijk::ReferenceFit::new(
                mol,
                r,
                o.basis_representation,
                &fit.auxiliary_basis_name,
                model.ax,
                model.range,
                budget.remaining_after(resident),
            )?;
            (jk.kernel(r, resident + jk.bytes, budget)?, Some(jk))
        }
        HartreeFockTwoElectronMode::Exact => {
            let mut kernel = Kernel::new(mol, r, &opts, resident, budget)?;
            kernel.set_exchange(
                mol,
                o.basis_representation,
                model.range.unwrap_or(CoulombKernel::Separated {
                    omega: 0.,
                    short_range: model.ax,
                    long_range: model.ax,
                }),
            )?;
            (kernel, None)
        }
    };
    let xc = model.xc.as_deref();
    if let Some(x) = &model.xc {
        use crate::hamiltonian::hartree_fock::hessian::ks::OrbitalKernel;
        let direct = matches!(work, Work::Gradient) && direct_xc_gradient(r);
        kernel.xc = Some(if direct {
            OrbitalKernel::Direct(Box::new(orbitals::DirectXc(x.clone())))
        } else {
            OrbitalKernel::Dense(x.orbital(r)?)
        });
    }
    Ok(Workspace {
        spins,
        aux,
        jk,
        ops: orbitals::Response { kernel, xc },
    })
}

/// Analytical MP2 gradient (Eh/bohr) on an RI-JK determinant. This
/// differentiates the fitted Fock matrix even for conventional MP2.
/// `auxiliary` controls the perturbative integrals alone. Both memory
/// limits are total MiB, never the reduced AO-to-MO scratch allowance.
pub fn closed_shell_rijk_mp2_gradient(
    mol: &mut Molecule,
    reference: &RhfResult,
    options: &RhfOptions,
    pt: &Mp2Options,
    auxiliary: Option<&str>,
) -> Result<Pt2Gradient> {
    pt.validate()?;
    ensure!(
        matches!(
            options.two_electron_mode,
            HartreeFockTwoElectronMode::Rijk(_)
        ) && pt.frozen_occupied_orbitals < reference.occupied_orbitals
            && auxiliary.is_none_or(|a| !a.trim().is_empty()),
        "invalid RI-JK MP2 gradient reference, correlation basis or frozen space"
    );
    let model = Model {
        xc: None,
        auxiliary: auxiliary.map(str::to_owned),
        os: 1.,
        ss: 1.,
        ax: 1.,
        range: None,
        tol: pt.denominator_tolerance,
        memory: pt.max_memory_mb,
        frozen: vec![(0..pt.frozen_occupied_orbitals).collect()],
    };
    let r = Reference::restricted(mol, reference, options)?;
    gradient(
        mol,
        &r,
        options,
        &model,
        &[reference.orbital_energies.as_slice()],
    )
}

/// Conventional RHF-MP2 nuclear Hessian including frozen-core response
/// and the correlated dipole derivatives. The supplied RHF determinant
/// must have been converged at the input geometry and with the same basis.
pub fn closed_shell_mp2_hessian(
    mol: &mut Molecule,
    reference: &RhfResult,
    options: &RhfOptions,
    pt: &Mp2Options,
) -> Result<Pt2Hessian> {
    pt.validate()?;
    ensure!(
        pt.frozen_occupied_orbitals < reference.occupied_orbitals,
        "invalid number of frozen occupied MP2 orbitals"
    );
    let model = Model {
        xc: None,
        auxiliary: None,
        os: 1.,
        ss: 1.,
        ax: 1.,
        range: None,
        tol: pt.denominator_tolerance,
        memory: pt.max_memory_mb,
        frozen: vec![(0..pt.frozen_occupied_orbitals).collect()],
    };
    let r = Reference::restricted(mol, reference, options)?;
    hessian(
        mol,
        &r,
        options,
        &model,
        &[reference.orbital_energies.as_slice()],
    )
}

/// Alpha and beta chemical cores may differ for unrestricted references.
/// The spin sectors enter one common variational response equation.
fn unrestricted_model(reference: &UhfResult, pt: &UmpOptions, aux: Option<&str>) -> Result<Model> {
    validate_occupations(reference, pt)?;
    ensure!(
        aux.is_none_or(|name| !name.trim().is_empty()),
        "RI-UMP2 needs a correlation-fitting basis"
    );
    Ok(Model {
        xc: None,
        auxiliary: aux.map(str::to_string),
        os: 1.,
        ss: 1.,
        ax: 1.,
        range: None,
        tol: pt.denominator_tolerance,
        memory: pt.max_memory_mb,
        frozen: vec![
            (0..pt.frozen_alpha_occupied_orbitals).collect(),
            (0..pt.frozen_beta_occupied_orbitals).collect(),
        ],
    })
}

/// Positive UHF-MP2 Cartesian gradient for an already converged UHF determinant.
pub fn unrestricted_mp2_gradient(
    mol: &mut Molecule,
    reference: &UhfResult,
    options: &RhfOptions,
    pt: &UmpOptions,
) -> Result<Pt2Gradient> {
    let r = Reference::unrestricted(mol, reference, options)?;
    gradient(
        mol,
        &r,
        options,
        &unrestricted_model(reference, pt, None)?,
        &[
            reference.alpha_orbital_energies.as_slice(),
            reference.beta_orbital_energies.as_slice(),
        ],
    )
}

/// Analytical UHF-MP2 nuclear Hessian and correlated IR response. Frozen
/// occupied orbitals still participate in the SCF and CPHF equations.
pub fn unrestricted_mp2_hessian(
    mol: &mut Molecule,
    reference: &UhfResult,
    options: &RhfOptions,
    pt: &UmpOptions,
) -> Result<Pt2Hessian> {
    let model = unrestricted_model(reference, pt, None)?;
    let mut r = Reference::unrestricted(mol, reference, options)?;
    // UHF drops the AO tensor. A fitted kernel supplies J/K only, so the
    // conventional pair Hessian still needs the bare operator for each
    // displaced pair product. Borrow it throughout the solve and charge
    // its storage once against the original total budget.
    let bare;
    if matches!(
        options.two_electron_mode,
        HartreeFockTwoElectronMode::Rijk(_)
    ) {
        let mut o = options.clone();
        o.max_memory_mb = o.max_memory_mb.min(model.memory);
        bare = crate::hamiltonian::hartree_fock::conventional_eris_after_rijk(mol, &o, r.nao())?.0;
        r.packed = Some(&bare);
    }
    hessian(
        mol,
        &r,
        options,
        &model,
        &[
            reference.alpha_orbital_energies.as_slice(),
            reference.beta_orbital_energies.as_slice(),
        ],
    )
}

/// Analytical RHF plus RI-MP2 nuclear Hessian with exactly the frozen
/// selection and auxiliary basis used by the RI energy and gradient.
/// The orbital response uses the full SCF Coulomb and exchange matrices.
pub fn closed_shell_frozen_core_ri_mp2_hessian(
    mol: &mut Molecule,
    reference: &RhfResult,
    options: &RhfOptions,
    pt: &RiMp2Options,
) -> Result<Pt2Hessian> {
    pt.validate()?;
    let selection = pt.resolved_selection(mol)?;
    let occ = super::frozen_core::FrozenCoreOrbitalSpaces::from_selection(
        &selection,
        reference.occupied_orbitals,
        reference.molecular_orbitals.ncols(),
    )?;
    let model = Model {
        os: 1.,
        ss: 1.,
        ax: 1.,
        range: None,
        tol: pt.denominator_tolerance,
        memory: pt.max_memory_mb,
        xc: None,
        auxiliary: Some(pt.auxiliary_basis.clone()),
        frozen: vec![occ.frozen_occupied().to_vec()],
    };
    let r = Reference::restricted(mol, reference, options)?;
    hessian(
        mol,
        &r,
        options,
        &model,
        &[reference.orbital_energies.as_slice()],
    )
}

/// UHF plus correlation-only RI-UMP2 nuclear gradient in Eh/bohr.
/// Independent occupied partitions are used for the two spin channels.
pub fn unrestricted_ri_mp2_gradient(
    mol: &mut Molecule,
    reference: &UhfResult,
    options: &RhfOptions,
    pt: &UmpOptions,
    aux: &str,
) -> Result<Pt2Gradient> {
    let r = Reference::unrestricted(mol, reference, options)?;
    gradient(
        mol,
        &r,
        options,
        &unrestricted_model(reference, pt, Some(aux))?,
        &[
            reference.alpha_orbital_energies.as_slice(),
            reference.beta_orbital_energies.as_slice(),
        ],
    )
}

/// Analytical RI-UMP2 force constants and mixed electric derivatives.
/// The reference uses four-centre UHF. Only the MP2 pair interaction is
/// fitted, using the same basis on both spins and at both derivative orders.
pub fn unrestricted_ri_mp2_hessian(
    mol: &mut Molecule,
    reference: &UhfResult,
    options: &RhfOptions,
    pt: &UmpOptions,
    aux: &str,
) -> Result<Pt2Hessian> {
    let r = Reference::unrestricted(mol, reference, options)?;
    hessian(
        mol,
        &r,
        options,
        &unrestricted_model(reference, pt, Some(aux))?,
        &[
            reference.alpha_orbital_energies.as_slice(),
            reference.beta_orbital_energies.as_slice(),
        ],
    )
}

/// First derivatives need only a single transpose solve. Do not construct
/// any nuclear Hessian integrals or perturbed amplitudes on this path.
pub(crate) fn gradient(
    mol: &mut Molecule,
    r: &Reference,
    o: &RhfOptions,
    model: &Model,
    e: &[&[f64]],
) -> Result<Pt2Gradient> {
    let mut timer = profile::Timings::new();
    let work = workspace(mol, r, o, model, e, Work::Gradient)?;
    timer.mark("reference response setup");
    first::compute(mol, r, o, model, work)
}

/// Second derivatives combine the same adjoint with all first-order
/// displacements and the mixed field response for IR intensities.
pub(crate) fn hessian(
    mol: &mut Molecule,
    r: &Reference,
    o: &RhfOptions,
    model: &Model,
    e: &[&[f64]],
) -> Result<Pt2Hessian> {
    let (state, mut ops) = prepare(mol, r, o, model, e, true)?;
    assembly::compute(mol, r, o, model, &state, &mut ops)
}
