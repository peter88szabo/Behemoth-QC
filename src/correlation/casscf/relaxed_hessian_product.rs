//! CI-relaxed orbital Hessian times a vector, with the CI response solved as a
//! linear equation instead of a CI re-solve.
//!
//! The two-step energy minimises the CI at every set of orbitals, so its
//! orbital Hessian is the CI-relaxed one (Golab, Yeager and Jorgensen, Chem.
//! Phys. 78, 175 (1983); the Schur complement of the full orbital-CI Hessian):
//!
//! ```text
//! H_rel v = d/dh g( C e^{hX}, c(h) ) |_0
//!         = [ g(C_h; gamma, Gamma) - g0 ] / h - (1/2)[G0, X]      fixed-CI part
//!         + g_lin( C; gamma', Gamma' )                            CI response
//! (H - E0) c' = -P [ H(C_h) c - H(C) c ] / h,    c' orthogonal to c
//! gamma' = <c'|E|c> + <c|E|c'>,  Gamma' likewise
//! ```
//!
//! The finite-difference product in [`super::stability`] re-solves the CI at
//! `C_h` and divides the gradient difference by `h = 1e-4`, which needs the CI
//! converged to ~1e-8 and still amplifies its error 1e4 times. Here the
//! iterative part is the response `c'`, which enters undivided: a relative
//! residual of ~1e-6 is plenty. The two remaining finite differences (the
//! active Hamiltonian applied to the fixed `c`, and the gradient at fixed
//! densities) involve no iterative solve at all. One integral build at `C_h`
//! serves both.
//!
//! Single state only (no state averaging, spin blocks or spin penalty): the
//! state-averaged response couples the roots, and those cases keep the
//! finite-difference product.

use std::cell::Cell;

use anyhow::{ensure, Result};
use ndarray::{Array1, Array2, Array4};

use super::ci::DirectCasHamiltonian;
use super::generalised_fock::{orbital_gradient_with_integrals, OrbitalGradientInput};
use super::integral_source::CasscfIntegralSource;
use super::options::CasscfOptions;
use super::orbital_hessian_product::FINITE_DIFFERENCE_ROTATION;
use super::orbital_integrals::OrbitalIntegrals;
use super::rdm::ActiveSpaceRdms;
use super::rdm_blocked::transition_density_matrices_blocked;
use super::rotation_space::{max_abs, RotationSpace};
use crate::correlation::xtb_correlation_methods::casci::Determinant;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::numeric::davidson::DavidsonOperator;
use crate::solver::orbital_rotation::matrix_exponential;

/// Relative residual of the CI response solve: the forward differences
/// around it carry ~1e-4 relative error, so tighter only costs iterations.
const RESPONSE_TOLERANCE: f64 = 1.0e-4;
const RESPONSE_MAX_ITERATIONS: usize = 100;
/// Smallest `|H_II - E0|` the diagonal preconditioner divides by.
const PRECONDITIONER_FLOOR: f64 = 1.0e-2;

/// Work counters, for the timings line.
#[derive(Debug, Clone, Copy, Default)]
pub struct RelaxedProductStatistics {
    pub products: usize,
    pub response_iterations: usize,
    pub integral_seconds: f64,
    pub response_seconds: f64,
    pub density_seconds: f64,
    pub gradient_seconds: f64,
}

pub struct RelaxedHessian<'a> {
    space: &'a RotationSpace,
    reference: &'a RhfResult,
    ao_eris: &'a dyn CasscfIntegralSource,
    orbitals: &'a Array2<f64>,
    inactive: Vec<usize>,
    active: Vec<usize>,
    n_alpha: usize,
    n_beta: usize,
    determinants: &'a [Determinant],
    ci: Array1<f64>,
    energy: f64,
    base: OrbitalIntegrals,
    hamiltonian: DirectCasHamiltonian,
    preconditioner: Array1<f64>,
    sigma0: Array1<f64>,
    rdms: &'a ActiveSpaceRdms,
    gradient0: Array2<f64>,
    density_free: Array2<f64>,
    statistics: Cell<RelaxedProductStatistics>,
    /// Central instead of forward differences for the two orbital
    /// derivatives: error O(h^2) for twice the integral builds.
    pub central: bool,
}

impl<'a> RelaxedHessian<'a> {
    /// `None` when the analytic response does not apply (several states,
    /// spin blocks, spin penalty): the caller keeps the finite-difference product.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        space: &'a RotationSpace,
        reference: &'a RhfResult,
        ao_eris: &'a dyn CasscfIntegralSource,
        options: &CasscfOptions,
        orbitals: &'a Array2<f64>,
        inactive: &[usize],
        active: &[usize],
        ci: &[f64],
        determinants: &'a [Determinant],
        rdms: &'a ActiveSpaceRdms,
    ) -> Result<Option<Self>> {
        if options.state_weights.len() != 1 || !options.spin_blocks.is_empty() || options.spin_penalty.is_some() {
            return Ok(None);
        }
        let first = determinants.first().ok_or_else(|| anyhow::anyhow!("no determinants"))?;
        let (n_alpha, n_beta) = (first.alpha_bits.count_ones() as usize, first.beta_bits.count_ones() as usize);
        let base = OrbitalIntegrals::build(
            orbitals,
            &reference.core_hamiltonian,
            reference.nuclear_repulsion_energy,
            ao_eris,
            inactive,
            active,
        )?;
        let hamiltonian = DirectCasHamiltonian::new(&base.active_space(active, n_alpha, n_beta)?)?;
        let ci = Array1::from(ci.to_vec());
        ensure!(ci.len() == hamiltonian.dimension(), "CI vector does not match the active space");
        let sigma0 = hamiltonian.apply(&ci)?;
        let energy = ci.dot(&sigma0) / ci.dot(&ci);
        let preconditioner = hamiltonian.diagonal()?.mapv(|d| {
            let shifted = d - energy;
            if shifted.abs() < PRECONDITIONER_FLOOR {
                PRECONDITIONER_FLOOR.copysign(shifted)
            } else {
                shifted
            }
        });
        let input = OrbitalGradientInput {
            molecular_orbitals: orbitals,
            core_hamiltonian: &reference.core_hamiltonian,
            ao_eris,
            inactive,
            active,
        };
        let gradient0 = orbital_gradient_with_integrals(&input, &base, &rdms.one_particle, &rdms.two_particle)?.gradient;
        let n = active.len();
        let density_free = orbital_gradient_with_integrals(
            &input,
            &base,
            &Array2::zeros((n, n)),
            &Array4::zeros((n, n, n, n)),
        )?
        .gradient;
        Ok(Some(Self {
            space,
            reference,
            ao_eris,
            orbitals,
            inactive: inactive.to_vec(),
            active: active.to_vec(),
            n_alpha,
            n_beta,
            determinants,
            ci,
            energy,
            base,
            hamiltonian,
            preconditioner,
            sigma0,
            rdms,
            gradient0,
            density_free,
            statistics: Cell::new(RelaxedProductStatistics::default()),
            central: false,
        }))
    }

    pub fn statistics(&self) -> RelaxedProductStatistics {
        self.statistics.get()
    }

    fn input<'b>(&'b self, orbitals: &'b Array2<f64>) -> OrbitalGradientInput<'b> {
        OrbitalGradientInput {
            molecular_orbitals: orbitals,
            core_hamiltonian: &self.reference.core_hamiltonian,
            ao_eris: self.ao_eris,
            inactive: &self.inactive,
            active: &self.active,
        }
    }

    /// Remove the component along `c`.
    fn project(&self, vector: &mut Array1<f64>) {
        let norm = self.ci.dot(&self.ci);
        let overlap = self.ci.dot(vector) / norm;
        vector.scaled_add(-overlap, &self.ci);
    }

    /// `(H - E0) x = rhs` with `x`, `rhs` orthogonal to `c`: preconditioned
    /// conjugate gradient in the orthogonal complement, where `H - E0` is
    /// positive (semi)definite for the lowest root.
    fn solve_response(&self, rhs: &Array1<f64>) -> Result<(Array1<f64>, usize)> {
        let rhs_norm = rhs.dot(rhs).sqrt();
        let mut x = Array1::<f64>::zeros(rhs.len());
        if rhs_norm == 0.0 {
            return Ok((x, 0));
        }
        let mut r = rhs.clone();
        let mut z = &r / &self.preconditioner;
        self.project(&mut z);
        let mut p = z.clone();
        let mut rz = r.dot(&z);
        for iteration in 1..=RESPONSE_MAX_ITERATIONS {
            let mut ap = self.hamiltonian.apply(&p)? - &(&p * self.energy);
            self.project(&mut ap);
            let curvature = p.dot(&ap);
            ensure!(curvature > 0.0, "CI response: H - E0 is not positive on the complement (not the lowest root?)");
            let alpha = rz / curvature;
            x.scaled_add(alpha, &p);
            r.scaled_add(-alpha, &ap);
            if r.dot(&r).sqrt() < RESPONSE_TOLERANCE * rhs_norm {
                return Ok((x, iteration));
            }
            z = &r / &self.preconditioner;
            self.project(&mut z);
            let rz_new = r.dot(&z);
            let beta = rz_new / rz;
            rz = rz_new;
            p = &z + &(&p * beta);
        }
        Ok((x, RESPONSE_MAX_ITERATIONS))
    }

    /// `H_rel v` in the packed parameters.
    pub fn apply(&self, vector: &[f64]) -> Result<Vec<f64>> {
        let largest = max_abs(vector);
        if largest == 0.0 {
            return Ok(vec![0.0; vector.len()]);
        }
        let mut stats = self.statistics.get();
        let h = FINITE_DIFFERENCE_ROTATION / largest;
        let generator = self.space.unpack(vector);

        // One integral build per displaced point serves both the fixed-CI
        // gradient and H(C_h) c.
        let at = |step: f64, stats: &mut RelaxedProductStatistics| -> Result<(Array2<f64>, Array1<f64>)> {
            let orbitals = self.orbitals.dot(&matrix_exponential(&(&generator * step)));
            let t = std::time::Instant::now();
            let integrals = OrbitalIntegrals::build(
                &orbitals,
                &self.reference.core_hamiltonian,
                self.reference.nuclear_repulsion_energy,
                self.ao_eris,
                &self.inactive,
                &self.active,
            )?;
            let hamiltonian = DirectCasHamiltonian::new(&integrals.active_space(&self.active, self.n_alpha, self.n_beta)?)?;
            let sigma = hamiltonian.apply(&self.ci)?;
            stats.integral_seconds += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let gradient = orbital_gradient_with_integrals(
                &self.input(&orbitals),
                &integrals,
                &self.rdms.one_particle,
                &self.rdms.two_particle,
            )?
            .gradient;
            stats.gradient_seconds += t.elapsed().as_secs_f64();
            Ok((gradient, sigma))
        };
        let (gradient_plus, sigma_plus) = at(h, &mut stats)?;
        let (gradient_difference, sigma_difference) = if self.central {
            let (gradient_minus, sigma_minus) = at(-h, &mut stats)?;
            ((gradient_plus - gradient_minus) / (2.0 * h), (sigma_plus - sigma_minus) / (2.0 * h))
        } else {
            ((gradient_plus - &self.gradient0) / h, (sigma_plus - &self.sigma0) / h)
        };
        let commutator = self.gradient0.dot(&generator) - generator.dot(&self.gradient0);
        let mut product = gradient_difference - commutator * 0.5;

        // CI response to the rotation.
        let t = std::time::Instant::now();
        let mut rhs = sigma_difference * -1.0;
        self.project(&mut rhs);
        let (response, iterations) = self.solve_response(&rhs)?;
        stats.response_seconds += t.elapsed().as_secs_f64();
        stats.response_iterations += iterations;

        let t = std::time::Instant::now();
        let ci = self.ci.as_slice().expect("contiguous");
        let transition = transition_density_matrices_blocked(
            response.as_slice().expect("contiguous"),
            ci,
            self.determinants,
            self.active.len(),
        )?;
        stats.density_seconds += t.elapsed().as_secs_f64();

        let t = std::time::Instant::now();
        let linear = orbital_gradient_with_integrals(
            &self.input(self.orbitals),
            &self.base,
            &transition.one_particle,
            &transition.two_particle,
        )?
        .gradient
            - &self.density_free;
        product += &linear;
        stats.gradient_seconds += t.elapsed().as_secs_f64();
        stats.products += 1;
        self.statistics.set(stats);
        Ok(self.space.pack(&product))
    }
}
