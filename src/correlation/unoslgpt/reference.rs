//! The strictly localized geminal (SLG) reference (theory note, Sec. 4).
//!
//! Each geminal `psi_mu = sum_kl C_kl k^+_beta l^+_alpha |vac>` lives in its
//! own subspace. For fixed fields of the others it is the ground (or the
//! chosen) eigenvector of
//!
//! ```text
//! <k_b l_a| H_mu |m_b n_a> = heff^b_km d_ln + heff^a_ln d_km + <kl|mn>,
//! heff^s = F^s - (own Coulomb and exchange of geminal mu),
//! ```
//!
//! and the fields are iterated to self-consistency. The energy is
//! `E_SLG = sum_mu E_mu,0 - 1/2 sum_mu sum_s Tr[P^s_mu (heff^s_mu - h_mu)]`.

use anyhow::{bail, Result};
use ndarray::Array2;

use super::integrals::MoIntegrals;
use super::partition::GeminalPartition;
use crate::numeric::linalg::LinAlg;

/// One geminal of the converged reference.
#[derive(Clone, Debug)]
pub(crate) struct Geminal {
    /// Global MO indices (one or two).
    pub orbitals: Vec<usize>,
    /// Coefficients of the reference state, `C[k_beta][l_alpha]`.
    pub coefficients: Array2<f64>,
    /// `E_mu,0`, the eigenvalue of the reference state.
    pub energy: f64,
    /// For a two-orbital subspace: all four eigenpairs of the M_S = 0
    /// problem, ascending, including the reference root.
    pub states: Vec<(f64, Array2<f64>)>,
    pub reference_root: usize,
    /// Effective one-electron Hamiltonians on the subspace (fields of all
    /// other geminals), alpha and beta.
    pub heff: [Array2<f64>; 2],
}

impl Geminal {
    pub fn dimension(&self) -> usize {
        self.orbitals.len()
    }

    /// The excited M_S = 0 states (all roots but the reference).
    pub fn excited(&self) -> impl Iterator<Item = &(f64, Array2<f64>)> {
        let skip = self.reference_root;
        self.states.iter().enumerate().filter(move |(k, _)| *k != skip).map(|(_, s)| s)
    }
}

pub(crate) struct SlgReference {
    pub geminals: Vec<Geminal>,
    /// Spin densities over the geminal orbitals (`n_g x n_g`).
    pub p: [Array2<f64>; 2],
    /// Fock matrices of the full reference over all MOs.
    pub fock: [Array2<f64>; 2],
    /// `E^(0) = sum_mu E_mu,0`.
    pub zero_order_energy: f64,
    /// Electronic SLG energy (no nuclear repulsion).
    pub energy: f64,
    pub iterations: usize,
}

impl SlgReference {
    /// `<S^2> = N/2 - sum_mu sum_ij C_ji C_ij` (theory note, Eq. s2).
    pub fn spin_squared(&self) -> f64 {
        let pairs = self.geminals.len() as f64;
        let overlap: f64 = self
            .geminals
            .iter()
            .map(|g| {
                let c = &g.coefficients;
                let d = c.nrows();
                let mut sum = 0.0;
                for i in 0..d {
                    for j in 0..d {
                        sum += c[(j, i)] * c[(i, j)];
                    }
                }
                sum
            })
            .sum();
        pairs - overlap
    }

    /// `heff^sigma_ij` between any two MOs: the full-reference Fock element
    /// minus the Coulomb and exchange of the geminals that own `i` and `j`.
    pub fn heff_cross(
        &self,
        ints: &MoIntegrals,
        owner: &[Option<usize>],
        spin: usize,
        i: usize,
        j: usize,
    ) -> f64 {
        let mut value = self.fock[spin][(i, j)];
        let mut excluded: Vec<usize> = Vec::with_capacity(2);
        for o in [owner[i], owner[j]].into_iter().flatten() {
            if !excluded.contains(&o) {
                excluded.push(o);
            }
        }
        for mu in excluded {
            value -= own_field(ints, &self.geminals[mu].orbitals, &self.p, spin, i, j);
        }
        value
    }
}

/// Coulomb and exchange of the geminal on `orbitals` at `(i, j)`:
/// `sum_kl D_kl (ij|kl) - P^s_kl (il|kj)`.
fn own_field(
    ints: &MoIntegrals,
    orbitals: &[usize],
    p: &[Array2<f64>; 2],
    spin: usize,
    i: usize,
    j: usize,
) -> f64 {
    let mut value = 0.0;
    for &k in orbitals {
        for &l in orbitals {
            let d = p[0][(k, l)] + p[1][(k, l)];
            value += d * ints.chem(i, j, k, l) - p[spin][(k, l)] * ints.chem(i, l, k, j);
        }
    }
    value
}

/// Triplet weight of a 2x2 coefficient matrix, `((C_01 - C_10)/sqrt2)^2`.
pub(crate) fn triplet_weight(c: &Array2<f64>) -> f64 {
    let t = (c[(0, 1)] - c[(1, 0)]) / std::f64::consts::SQRT_2;
    t * t
}

/// Open-shell singlet weight, `((C_01 + C_10)/sqrt2)^2`.
pub(crate) fn open_singlet_weight(c: &Array2<f64>) -> f64 {
    let t = (c[(0, 1)] + c[(1, 0)]) / std::f64::consts::SQRT_2;
    t * t
}

/// Fixes the arbitrary sign of an eigenvector: largest |element| positive.
fn fix_sign(mut c: Array2<f64>) -> Array2<f64> {
    let mut best = 0.0_f64;
    let mut sign = 1.0;
    for &v in c.iter() {
        if v.abs() > best + 1.0e-12 {
            best = v.abs();
            sign = v.signum();
        }
    }
    c *= sign;
    c
}

/// UHF geminal coefficients for corresponding-orbital overlap `lambda`
/// (theory note, Eq. Cuhf).
fn uhf_coefficients(lambda: f64) -> Array2<f64> {
    let alpha = 0.5 * lambda.clamp(-1.0, 1.0).acos();
    let (s, c) = alpha.sin_cos();
    Array2::from_shape_vec(
        (2, 2),
        vec![c * c, 0.5 * (2.0 * alpha).sin(), -0.5 * (2.0 * alpha).sin(), -s * s],
    )
    .expect("2x2")
}

/// Solves the coupled geminal problems to self-consistency.
///
/// `triplet_geminal`: the subspace that carries the triplet root, if any.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_reference(
    partition: &GeminalPartition,
    ints: &MoIntegrals,
    triplet_geminal: Option<usize>,
    initial: Option<&[Array2<f64>]>,
    max_iterations: usize,
    energy_tolerance: f64,
    coefficient_tolerance: f64,
    linalg: &LinAlg,
) -> Result<SlgReference> {
    let n_g = partition.n_geminal;
    let mut coefficients: Vec<Array2<f64>> = match initial {
        Some(c) => c.to_vec(),
        None => partition
            .subspaces
            .iter()
            .zip(&partition.overlaps)
            .map(|(orbitals, &lambda)| {
                if orbitals.len() == 2 {
                    uhf_coefficients(lambda)
                } else {
                    Array2::from_elem((1, 1), 1.0)
                }
            })
            .collect(),
    };
    let mut energies = vec![0.0; coefficients.len()];
    let mut converged = false;
    let mut iterations = 0;
    let mut p_used = densities(partition, &coefficients, n_g);

    for iteration in 1..=max_iterations.max(1) {
        iterations = iteration;
        // Damping of the densities that build the fields, only when plain
        // iteration has not settled (spin-polarized pairs can oscillate).
        let p_new = densities(partition, &coefficients, n_g);
        let mix = if iteration <= 20 {
            1.0
        } else if iteration <= 100 {
            0.5
        } else {
            0.25
        };
        for spin in 0..2 {
            p_used[spin] = &p_used[spin] * (1.0 - mix) + &p_new[spin] * mix;
        }
        let geminals = build_geminals(
            partition,
            ints,
            &p_used,
            &coefficients,
            triplet_geminal,
            iteration > 1,
            linalg,
        )?;
        let mut max_de = 0.0_f64;
        let mut max_dc = 0.0_f64;
        for (mu, g) in geminals.iter().enumerate() {
            max_de = max_de.max((g.energy - energies[mu]).abs());
            let dc = (&g.coefficients - &coefficients[mu]).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            max_dc = max_dc.max(dc);
            energies[mu] = g.energy;
            coefficients[mu] = g.coefficients.clone();
        }
        let dp = (0..2)
            .map(|spin| (&p_new[spin] - &p_used[spin]).iter().fold(0.0_f64, |m, v| m.max(v.abs())))
            .fold(0.0_f64, f64::max);
        if iteration > 1 && max_de < energy_tolerance && max_dc < coefficient_tolerance && dp < coefficient_tolerance {
            converged = true;
            break;
        }
    }
    if !converged {
        bail!("the SLG geminal coefficients did not converge in {max_iterations} iterations");
    }
    // One undamped pass with the densities of the final coefficients, so
    // every stored geminal is an exact eigenvector of its final Hamiltonian.
    let p = densities(partition, &coefficients, n_g);
    let geminals = build_geminals(partition, ints, &p, &coefficients, triplet_geminal, true, linalg)?;
    let (fa, fb) = ints.focks(&p[0], &p[1], linalg)?;
    let fock = [fa, fb];
    let zero_order_energy: f64 = geminals.iter().map(|g| g.energy).sum();
    let mut first_order = 0.0;
    for g in &geminals {
        for spin in 0..2 {
            for (a, &i) in g.orbitals.iter().enumerate() {
                for (b, &j) in g.orbitals.iter().enumerate() {
                    first_order -= 0.5 * p[spin][(i, j)] * (g.heff[spin][(a, b)] - ints.h[(i, j)]);
                }
            }
        }
    }
    Ok(SlgReference {
        geminals,
        p,
        fock,
        zero_order_energy,
        energy: zero_order_energy + first_order,
        iterations,
    })
}

/// Geminal eigenproblems in the fields of the densities `p`.
///
/// Root choice (paper, Sec. III): the lowest singlet-dominated root, or the
/// lowest triplet-dominated one in the triplet geminal. With `follow`, the
/// root of that spin class that overlaps most with `previous` is taken
/// instead, and its sign is aligned with `previous`, so near-degenerate roots
/// cannot swap between iterations.
fn build_geminals(
    partition: &GeminalPartition,
    ints: &MoIntegrals,
    p: &[Array2<f64>; 2],
    previous: &[Array2<f64>],
    triplet_geminal: Option<usize>,
    follow: bool,
    linalg: &LinAlg,
) -> Result<Vec<Geminal>> {
    let (fa, fb) = ints.focks(&p[0], &p[1], linalg)?;
    let fock = [fa, fb];
    let mut geminals = Vec::with_capacity(partition.subspaces.len());
    for (mu, orbitals) in partition.subspaces.iter().enumerate() {
        let d = orbitals.len();
        let mut heff = [Array2::<f64>::zeros((d, d)), Array2::<f64>::zeros((d, d))];
        for spin in 0..2 {
            for (a, &i) in orbitals.iter().enumerate() {
                for (b, &j) in orbitals.iter().enumerate() {
                    heff[spin][(a, b)] = fock[spin][(i, j)] - own_field(ints, orbitals, p, spin, i, j);
                }
            }
        }
        if d == 1 {
            let i = orbitals[0];
            let energy = heff[0][(0, 0)] + heff[1][(0, 0)] + ints.chem(i, i, i, i);
            geminals.push(Geminal {
                orbitals: orbitals.clone(),
                coefficients: Array2::from_elem((1, 1), 1.0),
                energy,
                states: vec![(energy, Array2::from_elem((1, 1), 1.0))],
                reference_root: 0,
                heff,
            });
            continue;
        }
        // Paper basis |k_b l_a>, index 2k + l.
        let mut h = Array2::<f64>::zeros((4, 4));
        for k in 0..2 {
            for l in 0..2 {
                for m in 0..2 {
                    for n in 0..2 {
                        let mut v = ints.dirac(orbitals[k], orbitals[l], orbitals[m], orbitals[n]);
                        if l == n {
                            v += heff[1][(k, m)];
                        }
                        if k == m {
                            v += heff[0][(l, n)];
                        }
                        h[(2 * k + l, 2 * m + n)] = v;
                    }
                }
            }
        }
        let (w, v) = linalg.eigh(&h)?;
        let mut order: Vec<usize> = (0..4).collect();
        order.sort_by(|&x, &y| w[x].partial_cmp(&w[y]).unwrap_or(std::cmp::Ordering::Equal));
        let mut states: Vec<(f64, Array2<f64>)> = order
            .iter()
            .map(|&k| {
                let c = Array2::from_shape_fn((2, 2), |(a, b)| v[(2 * a + b, k)]);
                (w[k], fix_sign(c))
            })
            .collect();
        // Degenerate roots (O2's two 1Delta_g components) are an arbitrary
        // mixture from the eigensolver. Rotate each degenerate pair so the
        // first vector has no open-shell singlet component, the form of the
        // paper's parametrization (its Eq. 10); the choice is then
        // deterministic, which matters because the second-order energy is
        // not invariant to it.
        let mut k = 0;
        while k + 1 < states.len() {
            if (states[k + 1].0 - states[k].0).abs() < 1.0e-8 {
                let os = |c: &Array2<f64>| (c[(0, 1)] + c[(1, 0)]) / std::f64::consts::SQRT_2;
                let (s1, s2) = (os(&states[k].1), os(&states[k + 1].1));
                if s1.abs() > 1.0e-12 || s2.abs() > 1.0e-12 {
                    let theta = (-s1).atan2(s2);
                    let (sn, cs) = theta.sin_cos();
                    let a = &states[k].1 * cs + &states[k + 1].1 * sn;
                    let b = &states[k + 1].1 * cs - &states[k].1 * sn;
                    states[k].1 = fix_sign(a);
                    states[k + 1].1 = fix_sign(b);
                }
                k += 2;
            } else {
                k += 1;
            }
        }
        let want_triplet = triplet_geminal == Some(mu);
        let class: Vec<usize> =
            (0..4).filter(|&k| (triplet_weight(&states[k].1) >= 0.5) == want_triplet).collect();
        let overlap = |k: usize| (&states[k].1 * &previous[mu]).sum();
        let root = if follow && !class.is_empty() {
            *class
                .iter()
                .max_by(|&&a, &&b| overlap(a).abs().partial_cmp(&overlap(b).abs()).unwrap_or(std::cmp::Ordering::Equal))
                .expect("nonempty class")
        } else {
            class.first().copied().unwrap_or(0)
        };
        if follow && overlap(root) < 0.0 {
            states[root].1 *= -1.0;
        }
        let (energy, c) = states[root].clone();
        geminals.push(Geminal {
            orbitals: orbitals.clone(),
            coefficients: c,
            energy,
            states,
            reference_root: root,
            heff,
        });
    }
    Ok(geminals)
}

/// Spin densities `P^a = C^T C`, `P^b = C C^T` per subspace, on the geminal
/// orbitals.
fn densities(partition: &GeminalPartition, coefficients: &[Array2<f64>], n_g: usize) -> [Array2<f64>; 2] {
    let mut pa = Array2::<f64>::zeros((n_g, n_g));
    let mut pb = Array2::<f64>::zeros((n_g, n_g));
    for (orbitals, c) in partition.subspaces.iter().zip(coefficients) {
        let a = c.t().dot(c);
        let b = c.dot(&c.t());
        for (x, &i) in orbitals.iter().enumerate() {
            for (y, &j) in orbitals.iter().enumerate() {
                pa[(i, j)] = a[(x, y)];
                pb[(i, j)] = b[(x, y)];
            }
        }
    }
    [pa, pb]
}
