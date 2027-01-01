//! Spin-orbital AC references: any multiplicity (and UHF for the limits).
//!
//! The spin-orbital reference is an [`AcReference`] over `2n` spin orbitals --
//! alpha `0..n`, beta `n..2n`, each with its own AO coefficients -- with
//! [`SpinConvention::SpinOrbital`]. Everything downstream (pair space, kernels
//! from factors, zero coupling, AC0, ACn, ffAC0) then runs unchanged in that
//! convention.
//!
//! # From a CASSCF root of any spin
//!
//! 1. spin-resolved active RDMs of the root (`spin_rdms`);
//! 2. **natural spin orbitals**: `gamma^a` and `gamma^b` diagonalised separately
//!    (the kernels need a diagonal 1-RDM per spin orbital);
//! 3. inactive and virtual orbitals canonical **per spin** for the Dyall
//!    one-body operator `f^s = h + J[D] - K[D^s]` (inactive Fock `F^I` is
//!    spin-independent: closed-shell inactive space); frozen CASSCF orbitals
//!    are left as they are;
//! 4. `fock = f^a (+) f^b`, `inactive_fock = F^I (+) F^I`, the spin-orbital
//!    active 2-RDM and cumulant; `generalised_fock` holds `2 F^so` in the active
//!    block (`F^so_tu = n_t f_tu + sum_(qrs active) (uq|rs) Lambda_tqrs`), the
//!    spin-summed-equivalent form the zero-coupling EKT formulas read.
//!
//! For a singlet root this is the same physics as the spin-free reference in
//! another basis; the AC energies must agree (tested).
//!
//! # From a UHF determinant
//!
//! No active space; alpha and beta orbitals are the UHF ones, `f^s` the UHF
//! Fock matrices. AC0 must then be UMP2 (tested end to end).

use anyhow::{ensure, Result};
use ndarray::{s, Array2, Array4};

use super::mo_factors::MoFactors;
use super::reference::{cumulant_in, AcReference, SpinConvention};
use super::spin_rdms::spin_resolved_rdms;
use crate::correlation::casscf::integral_source::CasscfIntegralSource;
use crate::correlation::casscf::CasscfResult;
use crate::hamiltonian::hartree_fock::UhfResult;
use crate::hamiltonian::hartree_fock::RhfResult;
use crate::integrals::cholesky_eri::CholeskyFactors;
use crate::numeric::linalg::{Backend, LinAlg};

/// `h + J[D_total] - K[D_spin]` in the AO basis, from the closed-shell Fock
/// builder (`fock(h, X) = h + J[X] - K[X]/2`, so `K[X] = 2 (J[X] - fock(0, X))`).
fn spin_fock(source: &dyn CasscfIntegralSource, h: &Array2<f64>, total: &Array2<f64>, spin_density: &Array2<f64>) -> Result<Array2<f64>> {
    let zero = Array2::<f64>::zeros(h.dim());
    let j = source.coulomb_batch(&[total.clone(), spin_density.clone()])?;
    let half_exchange_free = source.fock(&zero, spin_density)?; // J[Ds] - K[Ds]/2
    let k_spin = (&j[1] - &half_exchange_free) * 2.0;
    Ok(h + &j[0] - &k_spin)
}

/// Columns `list` of `c`.
fn columns(c: &Array2<f64>, list: &[usize]) -> Array2<f64> {
    Array2::from_shape_fn((c.nrows(), list.len()), |(r, k)| c[(r, list[k])])
}

/// Eigen-decomposition sorted by descending eigenvalue.
fn descending(matrix: &Array2<f64>) -> Result<(Vec<f64>, Array2<f64>)> {
    let sym = 0.5 * (matrix + &matrix.t());
    let (values, vectors) = LinAlg::new(Backend::Auto)?.eigh(&sym)?;
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    Ok((order.iter().map(|&k| values[k]).collect(), Array2::from_shape_fn(vectors.dim(), |(r, c)| vectors[(r, order[c])])))
}

/// Rotates `orbitals[:, list]` to the eigenvectors (ascending) of `f` restricted to them.
fn canonicalise_block(orbitals: &mut Array2<f64>, f_ao: &Array2<f64>, list: &[usize]) -> Result<()> {
    if list.is_empty() {
        return Ok(());
    }
    let c = columns(orbitals, list);
    let block = c.t().dot(f_ao).dot(&c);
    let sym = 0.5 * (&block + &block.t());
    let (_, vectors) = LinAlg::new(Backend::Auto)?.eigh(&sym)?;
    let rotated = c.dot(&vectors);
    for (k, &p) in list.iter().enumerate() {
        orbitals.column_mut(p).assign(&rotated.column(k));
    }
    Ok(())
}

/// Block-diagonal `a (+) b`.
fn direct_sum(a: &Array2<f64>, b: &Array2<f64>) -> Array2<f64> {
    let (n, m) = (a.nrows(), b.nrows());
    let mut out = Array2::<f64>::zeros((n + m, n + m));
    out.slice_mut(s![..n, ..n]).assign(a);
    out.slice_mut(s![n.., n..]).assign(b);
    out
}

impl AcReference {
    /// Spin-orbital reference of `root` of `casscf` (any multiplicity; the
    /// CI vectors in the record's `M_s` sector). `fixed_inactive` leading
    /// inactive orbitals (CASSCF frozen core) are not re-canonicalised.
    pub fn from_casscf_root_spin_orbital(
        rhf: &RhfResult,
        casscf: &CasscfResult,
        root: usize,
        factors: &CholeskyFactors,
        fixed_inactive: usize,
    ) -> Result<Self> {
        ensure!(casscf.ci_blocks.is_empty(), "AC on multi-spin state averages is not implemented");
        ensure!(root < casscf.state_energies.len() && root < casscf.ci_vectors.ncols(), "root {root} not in the CASSCF record");
        let c = &casscf.molecular_orbitals;
        let n = c.ncols();
        let inactive = casscf.inactive_orbitals.clone();
        let active = casscf.active_orbitals.clone();
        let na = active.len();
        let mut is_occupied = vec![false; n];
        for &p in inactive.iter().chain(&active) {
            is_occupied[p] = true;
        }
        let virtuals: Vec<usize> = (0..n).filter(|&p| !is_occupied[p]).collect();

        // 1. spin-resolved active densities in the record's active orbitals
        let psi = casscf.ci_vectors.column(root).to_vec();
        let rdms = spin_resolved_rdms(&casscf.determinants, na, &psi)?;

        // 2. natural spin orbitals (alpha, beta separately)
        let (occ_a, w_a) = descending(&rdms.one[0])?;
        let (occ_b, w_b) = descending(&rdms.one[1])?;
        let natural = rdms.rotated(&[w_a.clone(), w_b.clone()]);

        // 3. spin Fock matrices and per-spin canonical inactive/virtual orbitals
        let c_inactive = columns(c, &inactive);
        let c_active = columns(c, &active);
        let d_inactive = c_inactive.dot(&c_inactive.t());
        let d_alpha = &d_inactive + &c_active.dot(&rdms.one[0]).dot(&c_active.t());
        let d_beta = &d_inactive + &c_active.dot(&rdms.one[1]).dot(&c_active.t());
        let d_total = &d_alpha + &d_beta;
        let h = &rhf.core_hamiltonian;
        let source: &dyn CasscfIntegralSource = factors;
        let f_alpha = spin_fock(source, h, &d_total, &d_alpha)?;
        let f_beta = spin_fock(source, h, &d_total, &d_beta)?;
        let f_inactive = source.fock(h, &(&d_inactive * 2.0))?;
        let rotated_inactive: Vec<usize> = inactive[fixed_inactive.min(inactive.len())..].to_vec();
        let mut c_alpha = c.clone();
        let mut c_beta = c.clone();
        canonicalise_block(&mut c_alpha, &f_alpha, &rotated_inactive)?;
        canonicalise_block(&mut c_alpha, &f_alpha, &virtuals)?;
        canonicalise_block(&mut c_beta, &f_beta, &rotated_inactive)?;
        canonicalise_block(&mut c_beta, &f_beta, &virtuals)?;
        let nat_a = c_active.dot(&w_a);
        let nat_b = c_active.dot(&w_b);
        for (k, &t) in active.iter().enumerate() {
            c_alpha.column_mut(t).assign(&nat_a.column(k));
            c_beta.column_mut(t).assign(&nat_b.column(k));
        }

        // spin-orbital layout: alpha 0..n, beta n..2n
        let mut orbitals = Array2::<f64>::zeros((c.nrows(), 2 * n));
        orbitals.slice_mut(s![.., ..n]).assign(&c_alpha);
        orbitals.slice_mut(s![.., n..]).assign(&c_beta);
        let lift = |list: &[usize]| -> Vec<usize> { list.iter().copied().chain(list.iter().map(|&p| p + n)).collect() };
        let so_inactive = lift(&inactive);
        let so_active = lift(&active);
        let so_virtual = lift(&virtuals);
        let mut occupations = vec![0.0; 2 * n];
        for &i in &so_inactive {
            occupations[i] = 1.0;
        }
        for (k, &t) in active.iter().enumerate() {
            occupations[t] = occ_a[k];
            occupations[t + n] = occ_b[k];
        }
        let electrons_f: f64 = occupations.iter().sum();
        let electrons = electrons_f.round() as usize;
        ensure!((electrons_f - electrons as f64).abs() < 1.0e-6, "non-integer electron count {electrons_f}");
        let natural_orbital_residual = [&natural.one[0], &natural.one[1]]
            .iter()
            .flat_map(|g| g.indexed_iter().filter(|((x, y), _)| x != y).map(|(_, v)| v.abs()).collect::<Vec<_>>())
            .fold(0.0, f64::max);

        // 4. spin-orbital matrices
        let fock = direct_sum(&c_alpha.t().dot(&f_alpha).dot(&c_alpha), &c_beta.t().dot(&f_beta).dot(&c_beta));
        let inactive_fock = direct_sum(&c_alpha.t().dot(&f_inactive).dot(&c_alpha), &c_beta.t().dot(&f_inactive).dot(&c_beta));
        let core = direct_sum(&c_alpha.t().dot(h).dot(&c_alpha), &c_beta.t().dot(h).dot(&c_beta));
        // active spin-orbital 2-RDM, positions in so_active = [alpha actives, beta actives]
        let gamma2 = natural.spin_orbital();
        let lambda = cumulant_in(&gamma2, &so_active, &occupations, SpinConvention::SpinOrbital);

        let mut reference = Self::assemble(
            orbitals,
            so_inactive,
            so_active.clone(),
            so_virtual,
            occupations.clone(),
            gamma2,
            lambda,
            fock,
            inactive_fock,
            Array2::zeros((2 * n, 2 * n)),
            core,
            casscf.state_energies[root],
            electrons,
            natural_orbital_residual,
        )
        .into_spin_orbitals((0..2 * n).map(|p| if p < n { 0 } else { 1 }).collect());
        reference.generalised_fock = active_generalised_fock(&reference, factors)?;
        Ok(reference)
    }

    /// Spin-orbital reference of a UHF determinant (empty active space).
    pub fn from_uhf(uhf: &UhfResult) -> Result<Self> {
        let n = uhf.alpha_molecular_orbitals.ncols();
        let (ca, cb) = (&uhf.alpha_molecular_orbitals, &uhf.beta_molecular_orbitals);
        let mut orbitals = Array2::<f64>::zeros((ca.nrows(), 2 * n));
        orbitals.slice_mut(s![.., ..n]).assign(ca);
        orbitals.slice_mut(s![.., n..]).assign(cb);
        let occupied: Vec<usize> = (0..uhf.alpha_electrons).chain((0..uhf.beta_electrons).map(|p| p + n)).collect();
        let mut is_occupied = vec![false; 2 * n];
        for &p in &occupied {
            is_occupied[p] = true;
        }
        let virtuals: Vec<usize> = (0..2 * n).filter(|&p| !is_occupied[p]).collect();
        let occupations: Vec<f64> = (0..2 * n).map(|p| if is_occupied[p] { 1.0 } else { 0.0 }).collect();
        let fock = direct_sum(&ca.t().dot(&uhf.alpha_fock).dot(ca), &cb.t().dot(&uhf.beta_fock).dot(cb));
        let core = direct_sum(&ca.t().dot(&uhf.core_hamiltonian).dot(ca), &cb.t().dot(&uhf.core_hamiltonian).dot(cb));
        Ok(Self::assemble(
            orbitals,
            occupied,
            Vec::new(),
            virtuals,
            occupations,
            Array4::zeros((0, 0, 0, 0)),
            Array4::zeros((0, 0, 0, 0)),
            fock.clone(),
            fock,
            Array2::zeros((2 * n, 2 * n)),
            core,
            uhf.total_energy,
            uhf.alpha_electrons + uhf.beta_electrons,
            0.0,
        )
        .into_spin_orbitals((0..2 * n).map(|p| if p < n { 0 } else { 1 }).collect()))
    }
}

/// `2 F^so` on the active block: `F^so_tu = n_t f_tu + sum_(qrs active) (uq|rs) Lambda_tqrs`
/// (rows = density index), the spin-summed-equivalent form `zero_coupling` reads.
fn active_generalised_fock(reference: &AcReference, factors: &CholeskyFactors) -> Result<Array2<f64>> {
    let m = reference.number_of_orbitals();
    let active = &reference.active;
    let na = active.len();
    let mut out = Array2::<f64>::zeros((m, m));
    if na == 0 {
        return Ok(out);
    }
    let g = MoFactors::transform_for(factors, reference, active, active)?.dense_four_index();
    let lambda = &reference.active_cumulant;
    for (x, &t) in active.iter().enumerate() {
        for (y, &u) in active.iter().enumerate() {
            let mut value = reference.occupations[t] * reference.fock[(t, u)];
            for q in 0..na {
                for r in 0..na {
                    for s in 0..na {
                        value += g[(y, q, r, s)] * lambda[(x, q, r, s)];
                    }
                }
            }
            out[(t, u)] = 2.0 * value;
        }
    }
    Ok(out)
}
