//! Dense spin-orbital particle-particle ERPA at any coupling strength, ppAC0
//! and its split by integral class (development oracle path, small systems).
//!
//! # Pairs and metric
//!
//! Spin-orbital pairs `I = (p, q)`, `p > q` (layout `p` / `n + p`), with the pair
//! annihilator `a_p a_q` and creator `(a_p a_q)+ = a+_q a+_p`. The metric is
//! diagonal in natural orbitals, `S_II = 1 - n_p - n_q` (per-spin `n`): `+1`
//! for two virtuals (attachment), `-1` for two inactives (removal), `1 - n_t`
//! for virtual-active, `-n_t` for inactive-active, either sign for two active
//! orbitals. Inactive-virtual pairs have `S = 0` and drop out; so does any pair
//! with `|S|` below the threshold (`n_p + n_q ~ 1`, e.g. two half-filled active
//! orbitals).
//!
//! # The pp-ERPA problem (JCTC 2026, 22, 912, eqs 47-52)
//!
//! `A(alpha) z = omega S z`, `A(alpha) = A0 + alpha A1`, `A0 = A[H0]` (Dyall,
//! `kernel_dense::hamiltonian_piece`), `A1 = A[H] - A[H0]`, each from JPCL SI
//! eq S.2 (`pp_spin_orbital`). Normalised `z^T S z = +1` are the N+2
//! attachments (`nu+`), `-1` the N-2 removals (`nu-`); the branch is read from
//! the norm, never from the sign of `omega`.
//!
//! Solver: with `R = |S|^-1/2`, `A~ = R A R`, `J = sign S`, the problem is
//! `A~ z~ = omega J z~`. If `A~` is positive definite (all attachment and
//! removal energies positive -- the stable case), `M = A~^-1/2 J A~^-1/2` is
//! symmetric, `M y = mu y` gives `omega = 1/mu`, the branch `sign mu` and
//! `z~ = A~^-1/2 y / sqrt|mu|`. A matrix that is not positive definite is
//! reported, not worked around.
//!
//! # Energies
//!
//! ```text
//! W(alpha) = sum'_{I,J} Q_IJ <I||J> - sum'_{p>q} (1 - n_p)(1 - n_q) <pq||pq>,   Q = sum_+ (S z)(S z)^T
//! E_ppAC0  = sum_{+,-} (z_-^T A1 z_+)/(omega_- - omega_+) sum'_{I,J} (S z_+)_I (S z_-)_J <I||J>
//! ```
//!
//! (eqs 53, 79; the prime drops all-active quadruples). The second line is
//! `1/2 W'(0)`: within a branch the rotations cancel in the derivative of the
//! summed attachment projector, so only attachment-removal couplings enter and
//! no denominator inside a degenerate branch occurs. Both lines are checked
//! against each other by finite differences.
//!
//! # Class split
//!
//! `<I||J> = <pq|rs> - <pq|sr>`; each term is filed under the class of its
//! own integral (`integral_classes`), so the direct part of a (va)(oa) element
//! is class IIIa and its exchange part IIIb, as in GammCor's `vaao`/`vaao2`.

use std::collections::BTreeMap;

use anyhow::{bail, ensure, Result};
use ndarray::{Array2, Array4};

use super::integral_classes::{IntegralClass, OrbitalClass};
use super::kernel_dense::{hamiltonian_piece, HamiltonianPiece};
use super::pp_spin_orbital::{singlet_spin_orbital_densities, spin_orbital_integrals, SpinOrbitalPpKernel};
use super::rdm_completion::CompletedRdms;
use super::reference::{AcReference, SpinConvention};
use crate::integrals::quadrature::gauss_legendre_unit_interval;
use crate::numeric::linalg::{Backend, LinAlg};

/// Pair sector by the classes of its two orbitals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PpSector {
    Vv,
    Va,
    Aa,
    Ao,
    Oo,
}

/// Spin-orbital pp pairs `p > q` kept after the metric screening.
#[derive(Debug, Clone)]
pub struct PpPairSpace {
    /// Spatial orbitals `n`; spin orbitals are `0..2n`.
    pub n_orbitals: usize,
    pub pairs: Vec<(usize, usize)>,
    /// `S_II = 1 - n_p - n_q`.
    pub metric: Vec<f64>,
    pub sector: Vec<PpSector>,
    /// Pairs with `|S| <= threshold` (inactive-virtual pairs included).
    pub discarded: usize,
    /// Spatial class of every MO.
    pub class: Vec<OrbitalClass>,
}

impl PpPairSpace {
    pub fn build(reference: &AcReference, threshold: f64) -> Self {
        Self::build_sectors(reference, threshold, &[PpSector::Vv, PpSector::Va, PpSector::Aa, PpSector::Ao, PpSector::Oo])
    }

    /// Only the pairs of the listed sectors. `A0` is block diagonal by sector,
    /// so e.g. `[Va, Ao]` gives exactly the (va)/(oa) modes and the class-IIIa
    /// energy of the full space, without the (aa) block, which for an
    /// excited-state reference need not be positive definite.
    pub fn build_sectors(reference: &AcReference, threshold: f64, keep: &[PpSector]) -> Self {
        let n = reference.number_of_orbitals();
        let class: Vec<OrbitalClass> = (0..n).map(|p| OrbitalClass::of(reference, p)).collect();
        let mut space = Self { n_orbitals: n, pairs: Vec::new(), metric: Vec::new(), sector: Vec::new(), discarded: 0, class };
        // spin-free: spin orbitals p (alpha) and n + p (beta) of each MO;
        // spin-orbital reference: its orbitals already are the spin orbitals
        let m = spin_orbital_count(reference);
        for p in 0..m {
            for q in 0..p {
                let metric = 1.0 - reference.occupations[p % n] - reference.occupations[q % n];
                if metric.abs() <= threshold {
                    space.discarded += 1;
                    continue;
                }
                use OrbitalClass::{Active as A, Inactive as O, Virtual as V};
                let (x, y) = (space.class[p % n], space.class[q % n]);
                let (x, y) = if x <= y { (x, y) } else { (y, x) };
                let sector = match (x, y) {
                    (V, V) => PpSector::Vv,
                    (A, V) => PpSector::Va,
                    (A, A) => PpSector::Aa,
                    (O, A) => PpSector::Ao,
                    (O, O) => PpSector::Oo,
                    // (O, V): metric 1 - 1 - 0 = 0, removed above; the
                    // remaining arms are excluded by the sorting.
                    _ => unreachable!("inactive-virtual pairs have zero metric"),
                };
                if !keep.contains(&sector) {
                    space.discarded += 1;
                    continue;
                }
                space.pairs.push((p, q));
                space.metric.push(metric);
                space.sector.push(sector);
            }
        }
        space
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    fn spatial_class(&self, p: usize) -> OrbitalClass {
        self.class[p % self.n_orbitals]
    }

    /// All four orbitals of `<pq|rs>` active (the energy prime).
    fn all_active(&self, i: usize, j: usize) -> bool {
        let ((p, q), (r, s)) = (self.pairs[i], self.pairs[j]);
        [p, q, r, s].iter().all(|&x| self.spatial_class(x) == OrbitalClass::Active)
    }
}

/// Number of spin orbitals of the pp problem of `reference`.
fn spin_orbital_count(reference: &AcReference) -> usize {
    match reference.convention {
        SpinConvention::SpinFree => 2 * reference.number_of_orbitals(),
        SpinConvention::SpinOrbital => reference.number_of_orbitals(),
    }
}

/// `A0`, `A1` and the integrals over the kept pairs.
#[derive(Debug, Clone)]
pub struct DensePpProblem {
    pub zeroth: Array2<f64>,
    pub first: Array2<f64>,
    /// `<pq|rs>` and `<pq|sr>` for `I = (p, q)`, `J = (r, s)`.
    pub direct: Array2<f64>,
    pub exchange: Array2<f64>,
    /// `sum'_{p>q} (1 - n_p)(1 - n_q) <pq||pq>` over all spin-orbital pairs.
    pub reference_term: f64,
}

/// The pp-ERPA matrices of `reference` from dense chemists' MO integrals.
pub fn dense_pp_problem(reference: &AcReference, pairs: &PpPairSpace, integrals: &Array4<f64>) -> Result<DensePpProblem> {
    let n = reference.number_of_orbitals();
    ensure!(integrals.dim() == (n, n, n, n), "need the full MO integrals");
    let rdms = CompletedRdms::new(reference);
    let spin_orbital_input = reference.convention == SpinConvention::SpinOrbital;
    // eq S.3 densities: gamma_pq = <a+_q a_p>, Gamma_pqrs = <a+_r a+_s a_q a_p>
    let (gamma_so, gamma2_so) = if spin_orbital_input {
        let (one, two) = (rdms.dense_one_particle(), rdms.dense_two_particle());
        let m = one.nrows();
        (
            Array2::from_shape_fn((m, m), |(p, q)| one[(q, p)]),
            // Behemoth Gamma_abcd = <a+_a a+_c a_d a_b>: a = r, b = p, c = s, d = q
            Array4::from_shape_fn((m, m, m, m), |(p, q, r, s)| two[(r, p, s, q)]),
        )
    } else {
        singlet_spin_orbital_densities(&rdms.dense_one_particle(), &rdms.dense_two_particle())
    };
    // spin-orbital h and physicists' <pq|rs> = (pr|qs)
    let as_spin_orbital = |h: &Array2<f64>, g: &Array4<f64>| -> (Array2<f64>, Array4<f64>) {
        if spin_orbital_input {
            let m = h.nrows();
            (h.clone(), Array4::from_shape_fn((m, m, m, m), |(p, q, r, s)| g[(p, r, q, s)]))
        } else {
            spin_orbital_integrals(h, g)
        }
    };
    let tensor_of = |piece: HamiltonianPiece| -> Result<Array4<f64>> {
        let (h, g) = hamiltonian_piece(reference, integrals, piece);
        let (h_so, g_so) = as_spin_orbital(&h, &g);
        Ok(SpinOrbitalPpKernel::new(h_so, &g_so, gamma_so.clone(), gamma2_so.clone())?.dense_tensor())
    };
    let full = tensor_of(HamiltonianPiece::Full)?;
    let zero = tensor_of(HamiltonianPiece::ZerothOrder)?;
    let (_, g_so) = as_spin_orbital(&reference.core_hamiltonian, integrals);

    let k = pairs.len();
    let mut problem = DensePpProblem {
        zeroth: Array2::zeros((k, k)),
        first: Array2::zeros((k, k)),
        direct: Array2::zeros((k, k)),
        exchange: Array2::zeros((k, k)),
        reference_term: 0.0,
    };
    for (i, &(p, q)) in pairs.pairs.iter().enumerate() {
        for (j, &(r, s)) in pairs.pairs.iter().enumerate() {
            problem.zeroth[(i, j)] = zero[(p, q, r, s)];
            problem.first[(i, j)] = full[(p, q, r, s)] - zero[(p, q, r, s)];
            problem.direct[(i, j)] = g_so[(p, q, r, s)];
            problem.exchange[(i, j)] = g_so[(p, q, s, r)];
        }
    }
    let m = spin_orbital_count(reference);
    for p in 0..m {
        for q in 0..p {
            let both_active =
                pairs.spatial_class(p) == OrbitalClass::Active && pairs.spatial_class(q) == OrbitalClass::Active;
            if !both_active {
                let (np, nq) = (reference.occupations[p % n], reference.occupations[q % n]);
                problem.reference_term += (1.0 - np) * (1.0 - nq) * (g_so[(p, q, p, q)] - g_so[(p, q, q, p)]);
            }
        }
    }
    Ok(problem)
}

/// Solutions of `A z = omega S z`, normalised `z^T S z = +-1`.
#[derive(Debug, Clone)]
pub struct PpModes {
    /// Signed eigenvalues: `> 0` attachments, `< 0` removals (stable case).
    pub omega: Vec<f64>,
    /// `+1` attachment (N+2), `-1` removal (N-2), from the metric norm.
    pub branch: Vec<f64>,
    /// Eigenvectors, one column per mode.
    pub z: Array2<f64>,
    /// Transition densities `S z`.
    pub transition: Array2<f64>,
}

impl PpModes {
    fn columns(&self, branch: f64) -> Vec<usize> {
        (0..self.omega.len()).filter(|&k| self.branch[k] == branch).collect()
    }
}

/// `A z = omega S z` for symmetric `A` and diagonal indefinite `S` (see the
/// module notes); fails if `|S|^-1/2 A |S|^-1/2` is not positive definite.
pub fn solve_pp(a: &Array2<f64>, metric: &[f64]) -> Result<PpModes> {
    let k = metric.len();
    ensure!(a.dim() == (k, k), "pp matrix is {:?}, metric has {k} entries", a.dim());
    let scale: Vec<f64> = metric.iter().map(|s| 1.0 / s.abs().sqrt()).collect();
    let mut scaled = Array2::<f64>::zeros((k, k));
    for i in 0..k {
        for j in 0..k {
            scaled[(i, j)] = 0.5 * (a[(i, j)] + a[(j, i)]) * scale[i] * scale[j];
        }
    }
    let linalg = LinAlg::new(Backend::Auto)?;
    let (values, vectors) = linalg.eigh(&scaled)?;
    let lowest = values.iter().copied().fold(f64::INFINITY, f64::min);
    if lowest <= 0.0 {
        // Not positive definite: some attachment (removal) energy is negative
        // (positive), which happens for excited-state references (JCTC 2026
        // eqs 80-81). If the positive- and negative-metric pairs do not couple
        // (alpha = 0: (vv),(va) vs (oo),(ao); the (aa) block mixes both), each
        // part is an ordinary symmetric eigenproblem whatever the signs of omega.
        return solve_sign_separable(&scaled, metric, &scale, lowest);
    }
    // A~^-1/2
    let mut inverse_root = Array2::<f64>::zeros((k, k));
    for (c, &value) in values.iter().enumerate() {
        let factor = 1.0 / value.sqrt();
        let column = vectors.column(c);
        for i in 0..k {
            for j in 0..k {
                inverse_root[(i, j)] += factor * column[i] * column[j];
            }
        }
    }
    let mut m = inverse_root.clone();
    for i in 0..k {
        let sign = metric[i].signum();
        for j in 0..k {
            m[(i, j)] *= sign; // J A~^-1/2 (rows)
        }
    }
    let m = inverse_root.dot(&m);
    let m = 0.5 * (&m + &m.t());
    let (mu, y) = linalg.eigh(&m)?;
    let z_tilde = inverse_root.dot(&y);
    let mut modes = PpModes {
        omega: Vec::with_capacity(k),
        branch: Vec::with_capacity(k),
        z: Array2::zeros((k, k)),
        transition: Array2::zeros((k, k)),
    };
    for (c, &value) in mu.iter().enumerate() {
        ensure!(value.abs() > 1.0e-12, "pp mode with a null metric norm ({value:.2e}): tighten the pair screening");
        let norm = 1.0 / value.abs().sqrt();
        modes.omega.push(1.0 / value);
        modes.branch.push(value.signum());
        for i in 0..k {
            let z = scale[i] * z_tilde[(i, c)] * norm;
            modes.z[(i, c)] = z;
            modes.transition[(i, c)] = metric[i] * z;
        }
    }
    Ok(modes)
}

/// `A~ z~ = omega J z~` when `A~` has no coupling between the positive- and the
/// negative-metric pairs: `A~_++ z~ = omega z~` (norm +1) and
/// `A~_-- z~ = -omega z~` (norm -1), each a symmetric eigenproblem.
fn solve_sign_separable(scaled: &Array2<f64>, metric: &[f64], scale: &[f64], lowest: f64) -> Result<PpModes> {
    let k = metric.len();
    let plus: Vec<usize> = (0..k).filter(|&i| metric[i] > 0.0).collect();
    let minus: Vec<usize> = (0..k).filter(|&i| metric[i] < 0.0).collect();
    let largest = scaled.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let coupling = plus.iter().flat_map(|&i| minus.iter().map(move |&j| (i, j))).fold(0.0_f64, |m, (i, j)| m.max(scaled[(i, j)].abs()));
    if coupling > 1.0e-12 * largest.max(1.0) {
        bail!(
            "the metric-scaled pp-ERPA matrix is not positive definite (lowest eigenvalue {lowest:.3e}) and couples \
             attachment and removal pairs ({coupling:.2e}); the general indefinite case is not implemented"
        );
    }
    let linalg = LinAlg::new(Backend::Auto)?;
    let mut modes = PpModes { omega: Vec::with_capacity(k), branch: Vec::with_capacity(k), z: Array2::zeros((k, k)), transition: Array2::zeros((k, k)) };
    let mut column = 0;
    for (indices, sign) in [(&plus, 1.0), (&minus, -1.0)] {
        if indices.is_empty() {
            continue;
        }
        let block = Array2::from_shape_fn((indices.len(), indices.len()), |(x, y)| scaled[(indices[x], indices[y])]);
        let (values, vectors) = linalg.eigh(&block)?;
        for (c, &value) in values.iter().enumerate() {
            modes.omega.push(sign * value);
            modes.branch.push(sign);
            for (x, &i) in indices.iter().enumerate() {
                let z = scale[i] * vectors[(x, c)];
                modes.z[(i, column)] = z;
                modes.transition[(i, column)] = metric[i] * z;
            }
            column += 1;
        }
    }
    Ok(modes)
}

/// `W(alpha)`, eq 53 (see the module notes).
pub fn pp_integrand(pairs: &PpPairSpace, problem: &DensePpProblem, alpha: f64) -> Result<f64> {
    let a = &problem.zeroth + &problem.first.mapv(|v| alpha * v);
    let modes = solve_pp(&a, &pairs.metric)?;
    let attach = modes.columns(1.0);
    let k = pairs.len();
    let mut w = -problem.reference_term;
    for i in 0..k {
        for j in 0..k {
            if pairs.all_active(i, j) {
                continue;
            }
            let q: f64 = attach.iter().map(|&c| modes.transition[(i, c)] * modes.transition[(j, c)]).sum();
            w += q * (problem.direct[(i, j)] - problem.exchange[(i, j)]);
        }
    }
    Ok(w)
}

/// ppAC0 and its split by integral class.
#[derive(Debug, Clone)]
pub struct PpAc0 {
    pub correlation: f64,
    pub classes: BTreeMap<IntegralClass, f64>,
    /// Terms whose integral has no class (should be zero).
    pub unclassified: f64,
}

/// `E_ppAC0`, eq 79, from the alpha = 0 modes.
pub fn dense_ppac0(pairs: &PpPairSpace, problem: &DensePpProblem) -> Result<PpAc0> {
    let modes = solve_pp(&problem.zeroth, &pairs.metric)?;
    let (attach, remove) = (modes.columns(1.0), modes.columns(-1.0));
    let k = pairs.len();
    // T_IJ = sum_{+,-} (S z_+)_I D_{-+} (S z_-)_J,  D = (z_-^T A1 z_+)/(omega_- - omega_+)
    let a1_attach = problem.first.dot(&modes.z.select(ndarray::Axis(1), &attach));
    let mut weights = Array2::<f64>::zeros((remove.len(), attach.len()));
    for (b, &minus) in remove.iter().enumerate() {
        for (a, &plus) in attach.iter().enumerate() {
            let coupling: f64 = (0..k).map(|i| modes.z[(i, minus)] * a1_attach[(i, a)]).sum();
            weights[(b, a)] = coupling / (modes.omega[minus] - modes.omega[plus]);
        }
    }
    let x_plus = modes.transition.select(ndarray::Axis(1), &attach);
    let x_minus = modes.transition.select(ndarray::Axis(1), &remove);
    let t = x_plus.dot(&weights.t()).dot(&x_minus.t());

    let mut result = PpAc0 { correlation: 0.0, classes: BTreeMap::new(), unclassified: 0.0 };
    let class_of = |p: usize, q: usize, r: usize, s: usize| {
        // <pq|rs> = (pr|qs)
        IntegralClass::of_integral(
            pairs.spatial_class(p),
            pairs.spatial_class(r),
            pairs.spatial_class(q),
            pairs.spatial_class(s),
        )
    };
    for i in 0..k {
        for j in 0..k {
            if pairs.all_active(i, j) {
                continue;
            }
            let ((p, q), (r, s)) = (pairs.pairs[i], pairs.pairs[j]);
            for (value, class) in [
                (t[(i, j)] * problem.direct[(i, j)], class_of(p, q, r, s)),
                (-t[(i, j)] * problem.exchange[(i, j)], class_of(p, q, s, r)),
            ] {
                if value == 0.0 {
                    continue;
                }
                result.correlation += value;
                match class {
                    Some(c) => *result.classes.entry(c).or_insert(0.0) += value,
                    None => result.unclassified += value,
                }
            }
        }
    }
    Ok(result)
}

/// `1/2 W'(0)` by central differences (the AC0 oracle).
pub fn dense_ppac0_finite_difference(pairs: &PpPairSpace, problem: &DensePpProblem, step: f64) -> Result<f64> {
    let plus = pp_integrand(pairs, problem, step)?;
    let minus = pp_integrand(pairs, problem, -step)?;
    Ok(0.5 * (plus - minus) / (2.0 * step))
}

/// The full ppAC correlation energy `int_0^1 W(alpha)` (Gauss-Legendre).
pub fn dense_ppac(pairs: &PpPairSpace, problem: &DensePpProblem, nodes: usize) -> Result<f64> {
    let mut energy = 0.0;
    for (alpha, weight) in gauss_legendre_unit_interval(nodes) {
        energy += weight * pp_integrand(pairs, problem, alpha)?;
    }
    Ok(energy)
}
