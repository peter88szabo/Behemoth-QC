//! Restricted GW initial orbitals from the relaxed MP2 one-body density.
//!
//! This is an inverse ground-state problem, with a common, multiplicative
//! potential for both spin components. It supplies orbitals and eigenvalues.
//! GW still constructs its own charge response from those orbitals.
//! See Wu and Yang, J. Chem. Phys. 118, 2498 (2003) for the variational
//! inversion, <https://doi.org/10.1063/1.1535422>. Energies are in
//! hartree and lengths are in bohr.

use crate::{
    basis::{data, Role},
    correlation::{
        frozen_core::chemical_core_orbitals,
        gw,
        mp2::{closed_shell_mp2_density, Mp2Options},
        ri_mp2::factors::transform_three_center_left_to_ao,
    },
    hamiltonian::hartree_fock::{
        build_fock_matrix_with_exact_exchange_fraction, RhfOptions, RhfResult,
    },
    integrals::{
        ri_auxiliary_basis::RiAuxiliaryBasis,
        ri_j::expand_pair_matrix,
        ri_three_center::{build_ri_coulomb_integrals, RiCoulombIntegrals},
    },
    lowdin_gendiag::lowdin_orthogonalizer,
    molecule::Molecule,
    numeric::linalg::{Backend, LinAlg},
};
use anyhow::{ensure, Context, Result};
use ndarray::{s, Array1, Array2};

type Mat = Array2<f64>;
type Vector = Array1<f64>;

/// A converged local fit. The constructor checks the particle number, the
/// stationarity residual and the occupied–virtual gap before returning.
pub struct Mp2DensityReference {
    coefficients: Mat,
    energies: Vec<f64>,
    /// Coulomb fitting basis actually used for the local potential.
    pub basis: String,
    /// Number of accepted Newton updates.
    pub iterations: usize,
    /// Projected gradient norm relative to the norm of the target density.
    pub residual: f64,
    /// Chemical core omitted in MP2 amplitudes, retained in the density.
    pub frozen_orbitals: usize,
    /// RHF-MP2 correlation energy, in hartree.
    pub correlation_energy: f64,
}

/// Prefer a potential basis one cardinal number below the orbital basis.
/// At double zeta use the matching set. Missing entries use the explicit
/// correlation fitting basis. Consult embedded data even after installation.
fn potential_basis(molecule: &Molecule, fallback: &str) -> String {
    let mut names = molecule.atom.iter().map(|atom| {
        std::path::Path::new(&atom.basis.name)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase()
    });
    let orbital = names.next().unwrap_or_default();
    if names.any(|s| s != orbital) {
        return fallback.into();
    }
    let name = match orbital.as_str() {
        "def2-tzvp" | "def2-tzvpp" => "def2-svp",
        "def2-tzvpd" | "def2-tzvppd" => "def2-svpd",
        "def2-qzvp" => "def2-tzvp",
        "def2-qzvpp" => "def2-tzvpp",
        "def2-qzvpd" => "def2-tzvpd",
        "def2-qzvppd" => "def2-tzvppd",
        "cc-pvtz" => "cc-pvdz",
        "cc-pvqz" => "cc-pvtz",
        "cc-pv5z" => "cc-pvqz",
        "aug-cc-pvtz" => "aug-cc-pvdz",
        "aug-cc-pvqz" => "aug-cc-pvtz",
        "aug-cc-pv5z" => "aug-cc-pvqz",
        "def2-sv(p)" | "def2-svp" | "def2-svpd" | "cc-pvdz" | "aug-cc-pvdz" => orbital.as_str(),
        _ => return fallback.into(),
    };
    let candidate = format!("{name}-rifit");
    if data(&candidate, Role::Auxiliary).is_ok() {
        candidate
    } else {
        fallback.into()
    }
}

/// Immutable data for the dual maximization. Each column of `u` is a
/// Coulomb-normalized combination of raw auxiliary charge distributions.
struct Fit {
    ao: RiCoulombIntegrals,
    u: Mat,
    charge: Option<Vector>,
    x: Mat,
    fixed: Mat,
    target: Mat,
    occupied: usize,
    lambda: f64,
    budget: usize,
    backend: LinAlg,
}
struct Trial {
    c: Mat,
    eps: Vector,
    value: f64,
    weights: Vector,
}

impl Mp2DensityReference {
    /// Fit a conventional RHF-MP2 target including the orbital-response
    /// contribution. No nuclear derivative or SCF by a DFT functional is
    /// needed. `lambda` is a positive quadratic penalty in the Coulomb
    /// metric. `max_memory_mb` bounds the MP2 and RI transformations.
    pub fn from_rhf(
        molecule: &Molecule,
        rhf: &RhfResult,
        auxiliary: &str,
        lambda: f64,
        max_memory_mb: usize,
    ) -> Result<Self> {
        ensure!(
            lambda.is_finite() && lambda > 0.0,
            "MP2 fit strength must be positive"
        );
        ensure!(
            rhf.embedding.is_none() && rhf.converged,
            "a converged, isolated RHF reference is required for the MP2 fit"
        );
        let eri = rhf
            .packed_ao_electron_repulsion_integrals
            .as_ref()
            .context("the MP2 density needs conventional AO integrals")?;
        let frozen_orbitals = chemical_core_orbitals(molecule)?;
        let opts = Mp2Options {
            frozen_occupied_orbitals: frozen_orbitals,
            max_memory_mb,
            verbosity: 0,
            ..Default::default()
        };
        let (target, correlation_energy) = closed_shell_mp2_density(molecule, rhf, &opts)?;
        let electrons = (&target * &rhf.overlap).sum();
        let occupied = rhf.occupied_orbitals;
        ensure!(
            electrons > 1.0 && (electrons - 2. * occupied as f64).abs() < 1e-6,
            "inconsistent electron count in the relaxed MP2 density ({electrons})"
        );
        let basis = potential_basis(molecule, auxiliary);
        let aux = RiAuxiliaryBasis::load_correlation(molecule, &basis, rhf.basis_representation)?;
        let ao = build_ri_coulomb_integrals(molecule, &aux, rhf.basis_representation)?;
        let backend = LinAlg::new(Backend::Auto)?;
        let (d, v) = backend.eigh(&ao.metric)?;
        let max = d.iter().copied().fold(0., f64::max);
        ensure!(
            max.is_finite() && max > 0.0,
            "singular Coulomb metric for {basis}"
        );
        let kept: Vec<_> = (0..d.len()).filter(|&j| d[j] > 1e-8 * max).collect();
        ensure!(
            !kept.is_empty(),
            "no independent fitting functions in {basis}"
        );
        let u = Mat::from_shape_fn((v.nrows(), kept.len()), |(i, k)| {
            v[(i, kept[k])] / d[kept[k]].sqrt()
        });
        let charge = aux.charges().map(|raw| {
            let q = u.t().dot(&Vector::from(raw));
            let norm = q.dot(&q).sqrt();
            q / norm
        });
        if let Some(q) = &charge {
            ensure!(
                q.iter().all(|v| v.is_finite()),
                "invalid charge direction in {basis}"
            );
        }
        let x =
            lowdin_orthogonalizer(&rhf.overlap, RhfOptions::default().overlap_eigenvalue_floor)?;
        ensure!(
            occupied > 0 && occupied < x.ncols(),
            "the local potential needs a virtual space"
        );
        // The Fermi-Amaldi reference gives the isolated-system asymptote.
        // For charged auxiliary functions constrain the correction to have
        // zero net charge so it cannot change the 1/r coefficient.
        let j = build_fock_matrix_with_exact_exchange_fraction(
            &Mat::zeros(target.dim()),
            &target,
            eri,
            0.,
        )?;
        let fixed = &rhf.core_hamiltonian + &((1. - 1. / electrons) * j);
        let fit = Fit {
            ao,
            u,
            charge,
            x,
            fixed,
            target,
            occupied,
            lambda,
            budget: max_memory_mb,
            backend,
        };
        let (state, iterations, residual) = fit.maximize()?;
        ensure!(
            state.eps[occupied] > state.eps[occupied - 1],
            "closed gap in MP2 potential fit"
        );
        Ok(Self {
            coefficients: state.c,
            energies: state.eps.to_vec(),
            basis,
            iterations,
            residual,
            frozen_orbitals,
            correlation_energy,
        })
    }

    /// AO-by-MO coefficient matrix, normalized in the RHF overlap metric.
    pub fn coefficients(&self) -> &Mat {
        &self.coefficients
    }
    /// Ascending eigenvalues of the fitted one-particle Hamiltonian (Eh).
    pub fn energies(&self) -> &[f64] {
        &self.energies
    }
    /// Apply the requested GW active windows to the new spectrum.
    pub fn windows(
        &self,
        occupied: usize,
        options: &gw::GwOptions,
    ) -> Result<gw::GwOrbitalWindows> {
        gw::split_windows(&self.energies, occupied, self.energies.len(), options)
    }
}

impl Fit {
    /// Charge moments of a symmetric, spin-summed AO density. The packed
    /// density includes both off-diagonal entries of each unordered pair.
    fn project(&self, d: &Mat) -> Vector {
        // Contract both triangles. The correlated density need not be
        // bitwise symmetric, even when its antisymmetric norm is tiny.
        let mut raw = Vector::zeros(self.u.nrows());
        let packed = self.ao.three_center.pair_matrix();
        let mut pairs = packed.rows().into_iter();
        for mu in 0..d.nrows() {
            for nu in 0..=mu {
                let row = pairs.next().expect("one auxiliary row per AO pair");
                let w = if mu == nu {
                    d[(mu, nu)]
                } else {
                    d[(mu, nu)] + d[(nu, mu)]
                };
                if w != 0.0 {
                    raw.scaled_add(w, &row);
                }
            }
        }
        self.u.t().dot(&raw)
    }
    fn neutralize(&self, v: &mut Vector) {
        if let Some(q) = &self.charge {
            v.scaled_add(-q.dot(v), q);
        }
    }

    /// W(b) = 2 sum_occ eps_i(b) - Tr[D_target H(b)] - lambda |b|^2.
    /// The additive constants do not affect the optimum.
    fn trial(&self, b: &Vector) -> Result<Trial> {
        let packed = self.ao.three_center.pair_matrix().dot(&self.u.dot(b));
        let h = &self.fixed
            + &expand_pair_matrix(
                self.fixed.nrows(),
                packed.as_slice().context("invalid packed potential")?,
            );
        let (eps, v) = self.backend.eigh(&self.x.t().dot(&h).dot(&self.x))?;
        let c = self.x.dot(&v);
        let occupied = c.slice(s![.., ..self.occupied]);
        let weights = self.project(&(2.0 * occupied.dot(&occupied.t())));
        let value = 2. * eps.slice(s![..self.occupied]).sum()
            - (&self.target * &h).sum()
            - self.lambda * b.dot(b);
        Ok(Trial {
            c,
            eps,
            value,
            weights,
        })
    }

    /// The negative Hessian of the unpenalized dual is Z^T Z, with
    /// Z_ia,P = 2 (ia|P) / sqrt(eps_a - eps_i). Use a thin SVD of Z to
    /// avoid squaring the condition number or forming a large auxiliary
    /// square when the occupied–virtual space is smaller.
    fn curvature(&self, t: &Trial) -> Result<(Vector, Mat)> {
        use crate::numeric::{memory::MemoryBudget, tensor_contractions::row_major_gemm};
        use ndarray_linalg::{JobSvd, SVDDC};
        let (nao, nmo) = t.c.dim();
        let no = self.occupied;
        let nv = nmo - no;
        let (naux, rank) = self.u.dim();
        let budget = MemoryBudget::from_megabytes(self.budget)?.max_bytes() / 8;
        // Account for the partially transformed RI tensor, both panels
        // and the transition matrix. Linear dependence can reduce nmo.
        let work = no
            .saturating_mul(nao)
            .saturating_mul(naux)
            .saturating_add(nmo.saturating_mul(naux.saturating_add(rank)))
            .saturating_add(no.saturating_mul(nv).saturating_mul(rank));
        ensure!(
            work <= budget,
            "the MP2 potential transition panels exceed the memory budget"
        );
        let mut z = Mat::zeros((no * nv, rank));
        {
            let occ: Vec<_> = (0..no).collect();
            let ao =
                transform_three_center_left_to_ao(&self.ao.three_center, &t.c, &occ, self.budget)?;
            let c = t.c.as_standard_layout();
            let c = c.as_slice().context("missing MO coefficients")?;
            let u = self
                .u
                .as_slice()
                .context("non-contiguous metric transform")?;
            let mut mo = vec![0.; nmo * naux];
            let mut metric_panel = vec![0.; nmo * rank];
            let matrix = z.as_slice_mut().context("missing transition storage")?;
            for (p, dst) in ao
                .as_slice()
                .context("missing AO factors")?
                .chunks_exact(nao * naux)
                .zip(matrix.chunks_exact_mut(nv * rank))
            {
                // A fixed complete MO panel keeps the summation order
                // independent of the number of unoccupied orbitals.
                row_major_gemm(
                    true, false, nmo, naux, nao, 1., c, nmo, p, naux, 0., &mut mo, naux,
                );
                row_major_gemm(
                    false,
                    false,
                    nmo,
                    rank,
                    naux,
                    1.,
                    &mo,
                    naux,
                    u,
                    rank,
                    0.,
                    &mut metric_panel,
                    rank,
                );
                dst.copy_from_slice(&metric_panel[no * rank..]);
            }
        }
        for (ia, mut row) in z.rows_mut().into_iter().enumerate() {
            let gap = t.eps[no + ia % nv] - t.eps[ia / nv];
            ensure!(
                gap > 0.,
                "vanishing independent-particle gap in the MP2 fit"
            );
            row *= 2. / gap.sqrt();
        }
        if let Some(q) = &self.charge {
            let charge = z.dot(q);
            for (mut row, component) in z.rows_mut().into_iter().zip(charge) {
                row.scaled_add(-component, q);
            }
        }
        let (_, singular, vt) = z.svddc(JobSvd::Some)?;
        Ok((
            singular,
            vt.context("missing right singular vectors for MP2 fit")?,
        ))
    }

    /// Accept only steps that increase the penalized objective. Rejected
    /// steps increase the diagonal shift, leaving the density target fixed.
    fn maximize(&self) -> Result<(Trial, usize, f64)> {
        let target = self.project(&self.target);
        let norm = target.dot(&target).sqrt();
        ensure!(
            norm.is_finite() && norm > 0.,
            "empty MP2 target in the auxiliary basis"
        );
        let mut b = Vector::zeros(target.len());
        let mut state = self.trial(&b)?;
        let mut damping = None;
        for iteration in 0..=300 {
            let mut g = &state.weights - &target;
            g.scaled_add(-2. * self.lambda, &b);
            self.neutralize(&mut g);
            let residual = g.dot(&g).sqrt() / norm;
            if residual < 1e-8 {
                return Ok((state, iteration, residual));
            }
            ensure!(
                iteration < 300,
                "MP2 density fit did not converge (relative gradient {residual:e})"
            );
            let (s, vt) = self.curvature(&state)?;
            let scale = s[0] * s[0];
            ensure!(
                scale.is_finite() && scale > 0.0,
                "no independent transitions in the potential fit"
            );
            let mut shift = damping.unwrap_or(1e-3 * scale);
            let p = vt.dot(&g);
            // The component orthogonal to the thin right-singular space
            // sees only the positive regularizer and trial damping.
            let null = &g - &vt.t().dot(&p);
            let mut accepted = false;
            for _ in 0..=40 {
                let mu = 2. * self.lambda + shift;
                let step = vt.t().dot(&(&p / &s.mapv(|v| v * v + mu))) + &(&null / mu);
                let next = &b + &step;
                let test = self.trial(&next)?;
                if test.value > state.value {
                    b = next;
                    state = test;
                    damping = Some(shift / 4.);
                    accepted = true;
                    break;
                }
                shift = 4. * shift.max(1e-12 * scale);
            }
            ensure!(
                accepted,
                "MP2 density fit stalled (relative gradient {residual:e})"
            );
        }
        unreachable!("iteration limit is checked before the last update")
    }
}
