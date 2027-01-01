//! Generalized Hartree–Fock in a scalar spherical AO basis.
//! Each occupied orbital is a two-component vector. The exchange
//! contraction retains all four spin blocks of the one-body density.
use super::{
    build_packed_eris_for_reference, HartreeFockTwoElectronMode, RhfBasisRepresentation, RhfOptions,
};
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::molecule::Molecule;
use crate::molecule_integrals::PackedAoEri;
use crate::numeric::complex_linalg::{hermitian_eigh, lowdin_inverse_sqrt, Complex};
use crate::numeric::memory::{packed_eri_bytes, MemoryBudget};
use anyhow::{bail, ensure, Context, Result};
use ndarray::{Array1, Array2};
use ndarray_linalg::Solve;

/// Converged complex spinor HF result in [α spatial AOs, β spatial AOs] order.
/// Each orbital holds one electron. Energies are in hartree.
pub struct GeneralizedHfResult {
    pub total_energy: f64,
    pub orbital_energies: Array1<f64>,
    pub coefficients: Array2<Complex>,
    pub density: Array2<Complex>,
    pub fock: Array2<Complex>,
    pub overlap: Array2<Complex>,
    pub iterations: usize,
    pub residual: f64,
}

/// Conjugate transpose for complex AO operators and coefficients.
fn adjoint(a: &Array2<Complex>) -> Array2<Complex> {
    a.t().mapv(|z| z.conj())
}

/// Idempotent spinor density P=C_occ C_occ†, with occupation one per spinor.
fn density(c: &Array2<Complex>, ne: usize) -> Array2<Complex> {
    let occupied = c.slice(ndarray::s![.., ..ne]);
    occupied.dot(&occupied.t().mapv(|z| z.conj()))
}

/// F_{μσ,ντ}=h_{μσ,ντ}+δστ J_{μν}-Σλκ P_{λσ,κτ}(μλ|νκ).
/// Chemists' ERIs are real and spin independent; spin coherence enters through
/// the complex density. Summing both density orientations makes J real.
fn fock(
    h: &Array2<Complex>,
    p: &Array2<Complex>,
    eri: &PackedAoEri,
    exchange: bool,
) -> Array2<Complex> {
    let n = eri.number_of_aos();
    let mut f = h.clone();
    for mu in 0..n {
        for nu in 0..n {
            let mut j = 0.0;
            let mut exchange_block = [[Complex::new(0.0, 0.0); 2]; 2];
            for la in 0..n {
                for ka in 0..n {
                    j += (p[[la, ka]].re + p[[n + la, n + ka]].re) * eri.get(mu, nu, la, ka);
                    if exchange {
                        let v = eri.get(mu, la, nu, ka);
                        for s in 0..2 {
                            for t in 0..2 {
                                exchange_block[s][t] += p[[s * n + la, t * n + ka]] * v;
                            }
                        }
                    }
                }
            }
            for s in 0..2 {
                for t in 0..2 {
                    f[[s * n + mu, t * n + nu]] -= exchange_block[s][t];
                }
            }
            f[[mu, nu]] += j;
            f[[n + mu, n + nu]] += j;
        }
    }
    f
}

/// Real expectation Tr(P O), using the conjugate orientation implied by trace.
fn expectation(p: &Array2<Complex>, o: &Array2<Complex>) -> f64 {
    p.indexed_iter()
        .map(|((i, j), v)| (*v * o[[j, i]]).re)
        .sum()
}

/// Complex commutator in an orthonormal metric, zero at SCF stationarity.
fn residual(
    f: &Array2<Complex>,
    p: &Array2<Complex>,
    s: &Array2<Complex>,
    x: &Array2<Complex>,
) -> Array2<Complex> {
    adjoint(x).dot(&(f.dot(p).dot(s) - s.dot(p).dot(f))).dot(x)
}

/// Real-coefficient Pulay extrapolation of Hermitian Focks. The Gram matrix
/// uses Re Tr(E_i†E_j); this handles real and imaginary residuals together and
/// preserves Hermiticity. Singular histories fall back to the latest Fock.
fn extrapolate(history: &[(Array2<Complex>, Array2<Complex>)]) -> Array2<Complex> {
    let m = history.len();
    let mut b = Array2::<f64>::zeros((m + 1, m + 1));
    let mut rhs = Array1::<f64>::zeros(m + 1);
    rhs[m] = -1.0;
    for i in 0..m {
        b[[i, m]] = -1.0;
        b[[m, i]] = -1.0;
        for j in 0..m {
            b[[i, j]] = history[i]
                .1
                .iter()
                .zip(&history[j].1)
                .map(|(x, y)| (x.conj() * y).re)
                .sum();
        }
    }
    let scale = (0..m)
        .map(|i| b[[i, i]].abs())
        .fold(0.0, f64::max)
        .max(1e-30);
    for i in 0..m {
        for j in 0..m {
            b[[i, j]] /= scale;
        }
        b[[i, i]] += 1e-14;
    }
    let Ok(weights) = b.solve_into(rhs) else {
        return history[m - 1].0.clone();
    };
    if weights.iter().any(|v| !v.is_finite() || v.abs() > 1e5) {
        return history[m - 1].0.clone();
    }
    let mut out = history[m - 1].0.mapv(|_| Complex::new(0.0, 0.0));
    for (i, (f, _)) in history.iter().enumerate() {
        out.scaled_add(Complex::new(weights[i], 0.0), f);
    }
    out
}

/// Minimize the scalar HF energy over complex two-component orbitals.
/// This calculation fixes only the electron count. It does not impose
/// a value of S_z and the result need not have definite total spin.
/// Exact stored integrals, isolated molecules and spherical AOs only.
pub fn generalized_hartree_fock(
    molecule: &mut Molecule,
    options: &RhfOptions,
) -> Result<GeneralizedHfResult> {
    let result = generalized_scf(molecule, options, None)?;
    molecule.energy = result.total_energy;
    Ok(result)
}

/// The optional local-density functional returns its energy and the
/// Hermitian derivative with respect to the full density matrix.
pub(crate) type SpinorXc<'a> = &'a dyn Fn(&Array2<Complex>) -> Result<(f64, Array2<Complex>)>;

/// Shared complex variational solver for HF and pure noncollinear local KS.
/// For KS, E=Tr(Ph)+Tr(PJ)/2+E_xc+E_nuc and F=h+J+V_xc.
/// The factor one-half applies only to Hartree, never to the XC energy.
pub(crate) fn generalized_scf(
    molecule: &mut Molecule,
    options: &RhfOptions,
    xc: Option<SpinorXc<'_>>,
) -> Result<GeneralizedHfResult> {
    options.validate()?;
    ensure!(
        molecule.method.point_charge_embedding.is_none()
            && molecule.method.coulomb_embedding.is_none()
            && molecule.method.elec_field == [0.0; 3],
        "spinor HF currently requires no external field or embedding"
    );
    ensure!(
        matches!(options.two_electron_mode, HartreeFockTwoElectronMode::Exact),
        "spinor HF currently requires exact ERIs"
    );
    ensure!(
        options.basis_representation == RhfBasisRepresentation::Spherical,
        "spinor HF requires spherical AOs"
    );
    molecule.flatten_atom_orbital_info_for_hamiltonian();
    let basis = MolecularSphericalBasis::new(molecule);
    let n = basis.spherical_count();
    let ne = molecule.electron_count()?;
    let budget = MemoryBudget::from_megabytes(options.max_memory_mb)?;
    let bytes = packed_eri_bytes(n)
        .and_then(|v| v.checked_add(n.saturating_mul(n).saturating_mul(1600)))
        .context("spinor HF memory estimate overflow")?;
    ensure!(
        bytes <= budget.max_bytes(),
        "spinor HF retained integrals and matrices exceed the memory budget"
    );
    let s0 = basis.transform_operator(&molecule.build_overlap_matrix())?;
    let h0 = basis.transform_operator(
        &(molecule.build_kinetic_matrix() + molecule.build_nuclear_attraction_matrix()),
    )?;
    let mut s = Array2::<Complex>::zeros((2 * n, 2 * n));
    let mut h = Array2::<Complex>::zeros((2 * n, 2 * n));
    for spin in 0..2 {
        for i in 0..n {
            for j in 0..n {
                s[[spin * n + i, spin * n + j]] = s0[[i, j]].into();
                h[[spin * n + i, spin * n + j]] += h0[[i, j]];
            }
        }
    }
    let x = lowdin_inverse_sqrt(&s, options.overlap_eigenvalue_floor)?;
    ensure!(
        ne > 0 && ne <= x.ncols(),
        "electron count exceeds retained spinor space"
    );
    let diagonalize = |f: &Array2<Complex>| -> Result<(Array1<f64>, Array2<Complex>)> {
        let (e, c) = hermitian_eigh(&adjoint(&x).dot(f).dot(&x))?;
        Ok((e, x.dot(&c)))
    };
    let (_, c) = diagonalize(&h)?;
    let mut p = density(&c, ne);
    let eri = build_packed_eris_for_reference(molecule, options);
    let enuc = super::matrices::nuclear_repulsion_energy(molecule)?;
    let build = |p: &Array2<Complex>| -> Result<(f64, Array2<Complex>)> {
        let mut f = fock(&h, p, &eri, xc.is_none());
        let mut energy = 0.5 * expectation(p, &(&h + &f)) + enuc;
        if let Some(integrate) = xc {
            let (exc, vxc) = integrate(p)?;
            ensure!(
                vxc.dim() == f.dim() && exc.is_finite(),
                "invalid spinor XC result"
            );
            energy += exc;
            f += &vxc;
        }
        Ok((energy, f))
    };
    let label = if xc.is_some() {
        "Spinor KS"
    } else {
        "Spinor HF"
    };
    let mut history = Vec::new();
    let mut previous_energy = f64::INFINITY;
    let mut change = f64::INFINITY;
    let mut last_residual = f64::INFINITY;
    for iteration in 1..=options.max_iterations {
        let (e, f) = build(&p)?;
        let error = residual(&f, &p, &s, &x);
        last_residual =
            (error.iter().map(|v| v.norm_sqr()).sum::<f64>() / error.len() as f64).sqrt();
        if options.verbosity > 0 {
            println!(
                "{label} {iteration:3}  E={e:.12}  dP={change:.3e}  residual={last_residual:.3e}"
            );
        }
        // Energy and the occupied/virtual orbital gradient determine HF
        // stationarity. An AO density-change threshold is unsuitable for an
        // open-shell atom because a degenerate occupied subspace can
        // rotate at constant energy. Check the canonical density below.
        if (e - previous_energy).abs() < options.energy_tolerance
            && last_residual < options.density_tolerance.max(1e-10)
        {
            let (energies, c) = diagonalize(&f)?;
            let final_p = density(&c, ne);
            let (final_energy, final_f) = build(&final_p)?;
            let final_error = residual(&final_f, &final_p, &s, &x);
            let norm = (final_error.iter().map(|v| v.norm_sqr()).sum::<f64>()
                / final_error.len() as f64)
                .sqrt();
            if norm < options.density_tolerance.max(1e-9) {
                return Ok(GeneralizedHfResult {
                    total_energy: final_energy,
                    orbital_energies: energies,
                    coefficients: c,
                    density: final_p,
                    fock: final_f,
                    overlap: s,
                    iterations: iteration,
                    residual: norm,
                });
            }
        }
        previous_energy = e;
        history.push((f, error));
        if history.len() > options.diis_subspace.max(2).min(12) {
            history.remove(0);
        }
        let trial = if history.len() > 1 {
            extrapolate(&history)
        } else {
            history[0].0.clone()
        };
        let (_, c) = diagonalize(&trial)?;
        let mut next = density(&c, ne);
        if iteration < 3 {
            next = next.mapv(|v| v * 0.75) + p.mapv(|v| v * 0.25);
        }
        change = next
            .iter()
            .zip(&p)
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0, f64::max);
        p = next;
    }
    bail!("{label} did not converge in {} iterations (density change {change:.3e}, residual {last_residual:.3e})",options.max_iterations)
}
