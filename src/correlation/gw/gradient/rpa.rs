//! Analytic nuclear gradient of the direct-RPA total energy
//! `E = E_EXX[D] + E_c^dRPA` on a closed-shell HF or Kohn-Sham reference.
//!
//! # Correlation energy (plasmon formula)
//!
//! With `Delta_ia = eps_a - eps_i`, `V_ia,jb = (ia|jb)` over the active window
//! and `s = sqrt(Delta)`,
//!
//! ```text
//! K   = Delta^2 + 4 s V s          (= (A-B)^1/2 (A+B) (A-B)^1/2, A-B = Delta)
//! E_c = 1/2 tr K^1/2 - 1/2 tr Delta - tr V
//! ```
//!
//! `tr f(K)` has the gradient `f'(K)`, so no eigenvector derivative and no
//! divided difference appears:
//!
//! ```text
//! Kbar          = 1/4 K^-1/2
//! Vbar_ia,jb    = 4 s_ia Kbar_ia,jb s_jb - delta_ia,jb
//! Deltabar_ia   = 2 Delta_ia Kbar_ia,ia + (4/s_ia) sum_jb Kbar_ia,jb V_ia,jb s_jb - 1/2
//! ```
//!
//! This is the plasmon-route counterpart of the ring-CCD Lagrangian of
//! Rekkedal et al. (JCP 139, 081101, 2013) and of the imaginary-frequency RI
//! formulation of Burow, Bates, Furche and Eshuis (JCTC 10, 180, 2014).
//!
//! # Reference energy
//!
//! `E_EXX[D]` is the Hartree-Fock energy expression on the reference density
//! (the SCF energy itself for HF). On a Kohn-Sham reference it is not
//! variational; its orbital dependence `dE = tr(F_HF[D] dD)` goes through the
//! same Z-vector as the correlation part
//! ([`MolecularOrbitalAdjoint::exchange_only_energy`]).

use anyhow::{anyhow, ensure, Result};
use ndarray::{Array2, Array4};

use crate::hamiltonian::hartree_fock::{build_nuclear_repulsion_gradient, RhfResult};
use crate::molecule::Molecule;
use crate::numeric::linalg::{Backend, LinAlg};

use super::super::orbital_windows::GwOrbitalWindows;
use super::super::reference::GwReference;
use super::super::restricted_driver::{
    reference_from_restricted_hartree_fock, windows_for, GwOptions,
};
use super::super::total_energy::restricted_hartree_fock_reference_energy;
use super::driver::GwIntegralSource;
use super::factorised::{pair_list, FactorAdjointAccumulator, MoFactors};
use super::orbital_response::{
    rhf_relaxed_gradient, FittedIntegralAdjoint, IntegralAdjoint, MolecularOrbitalAdjoint,
    RelaxedGradient,
};
use super::GwGradientOptions;

/// Gradient of the direct-RPA total energy.
#[derive(Clone, Debug)]
pub struct RpaGradientResult {
    /// `E_EXX[D]` including the nuclear repulsion, hartree.
    pub reference_energy: f64,
    /// `E_c^dRPA` (plasmon formula), hartree.
    pub correlation_energy: f64,
    /// `reference_energy + correlation_energy`.
    pub total_energy: f64,
    /// `dE/dR`, hartree per bohr.
    pub gradient: Vec<[f64; 3]>,
    pub relaxation: RelaxedGradient,
}

/// The dRPA correlation energy and its adjoints over the screening window.
pub(crate) struct RpaCorrelation {
    pub energy: f64,
    /// `dE_c/d eps_p`, every orbital.
    pub orbital_energies: Vec<f64>,
    /// `dE_c/d(ia|jb)`, window-local `(o, v, o, v)`.
    pub coulomb: Array4<f64>,
}

/// `E_c^dRPA` and its adjoints for `(ia|jb)` over `windows.screening()`.
pub(crate) fn rpa_correlation(
    coulomb: &Array4<f64>,
    orbital_energies: &[f64],
    windows: &GwOrbitalWindows,
) -> Result<RpaCorrelation> {
    let screening = windows.screening();
    let occupied = screening.active_occupied();
    let virtuals = screening.active_virtual();
    let (o, v) = (occupied.len(), virtuals.len());
    ensure!(
        coulomb.dim() == (o, v, o, v),
        "the (ia|jb) block is {:?}, expected {:?}",
        coulomb.dim(),
        (o, v, o, v)
    );
    let pairs = o * v;
    let mut gap = vec![0.0; pairs];
    for i in 0..o {
        for a in 0..v {
            let value = orbital_energies[virtuals.start + a] - orbital_energies[occupied.start + i];
            ensure!(value > 0.0, "non-positive orbital-energy gap in the dRPA window");
            gap[i * v + a] = value;
        }
    }
    let root: Vec<f64> = gap.iter().map(|g| g.sqrt()).collect();
    let v_matrix = coulomb
        .view()
        .into_shape((pairs, pairs))
        .map_err(|error| anyhow!("(ia|jb) reshape: {error}"))?
        .to_owned();
    let mut k = Array2::<f64>::zeros((pairs, pairs));
    for ia in 0..pairs {
        for jb in 0..pairs {
            k[(ia, jb)] = 4.0 * root[ia] * v_matrix[(ia, jb)] * root[jb];
        }
        k[(ia, ia)] += gap[ia] * gap[ia];
    }
    let (values, vectors) = LinAlg::new(Backend::Auto)?.eigh_divide_conquer(&k)?;
    ensure!(
        values.iter().all(|value| *value > 0.0),
        "the dRPA problem has a non-positive eigenvalue (lowest {:.3e}); the reference is unstable",
        values.iter().cloned().fold(f64::INFINITY, f64::min)
    );
    let trace_v: f64 = (0..pairs).map(|ia| v_matrix[(ia, ia)]).sum();
    let energy = 0.5 * values.iter().map(|value| value.sqrt()).sum::<f64>()
        - 0.5 * gap.iter().sum::<f64>()
        - trace_v;

    // Kbar = 1/4 Q diag(lambda^-1/2) Q^T.
    let mut scaled = vectors.clone();
    for (m, value) in values.iter().enumerate() {
        let factor = 0.25 / value.sqrt();
        scaled.column_mut(m).mapv_inplace(|x| x * factor);
    }
    let k_bar = scaled.dot(&vectors.t());

    let mut coulomb_bar = Array2::<f64>::zeros((pairs, pairs));
    let mut gap_bar = vec![0.0; pairs];
    for ia in 0..pairs {
        let mut row = 0.0;
        for jb in 0..pairs {
            coulomb_bar[(ia, jb)] = 4.0 * root[ia] * k_bar[(ia, jb)] * root[jb];
            row += k_bar[(ia, jb)] * v_matrix[(ia, jb)] * root[jb];
        }
        coulomb_bar[(ia, ia)] -= 1.0;
        gap_bar[ia] = 2.0 * gap[ia] * k_bar[(ia, ia)] + 4.0 * row / root[ia] - 0.5;
    }
    let mut orbital_bar = vec![0.0; orbital_energies.len()];
    for i in 0..o {
        for a in 0..v {
            let value = gap_bar[i * v + a];
            orbital_bar[virtuals.start + a] += value;
            orbital_bar[occupied.start + i] -= value;
        }
    }
    Ok(RpaCorrelation {
        energy,
        orbital_energies: orbital_bar,
        coulomb: coulomb_bar
            .into_shape((o, v, o, v))
            .map_err(|error| anyhow!("(ia|jb) adjoint reshape: {error}"))?,
    })
}

/// The MO adjoint of `E_EXX + E_c^dRPA`.
pub(crate) fn rpa_molecular_orbital_adjoint<'a>(
    correlation: &RpaCorrelation,
    windows: &GwOrbitalWindows,
    integrals: GwIntegralSource<'a>,
    factors: Option<&MoFactors>,
) -> Result<MolecularOrbitalAdjoint<'a>> {
    let orbitals = correlation.orbital_energies.len();
    let screening = windows.screening();
    let occupied = screening.active_occupied();
    let virtuals = screening.active_virtual();
    let (o, v) = (occupied.len(), virtuals.len());
    let integral_adjoint = match (integrals.three_index(), factors) {
        (None, _) => {
            let mut dense = Array4::<f64>::zeros((orbitals, orbitals, orbitals, orbitals));
            for ((i, a, j, b), value) in correlation.coulomb.indexed_iter() {
                dense[(occupied.start + i, virtuals.start + a, occupied.start + j, virtuals.start + b)] +=
                    value;
            }
            IntegralAdjoint::Dense(dense)
        }
        (Some(source), Some(factors)) => {
            let mut accumulator = FactorAdjointAccumulator::new(factors);
            let ov = pair_list(occupied.clone(), virtuals.clone());
            let block = correlation
                .coulomb
                .view()
                .into_shape((o * v, o * v))
                .map_err(|error| anyhow!("coulomb adjoint reshape: {error}"))?;
            accumulator.add_block(&block, &ov, &ov);
            IntegralAdjoint::Fitted(FittedIntegralAdjoint {
                source,
                raw: factors.raw.clone(),
                three_center: accumulator.three_center,
                metric: accumulator.metric,
            })
        }
        (Some(_), None) => return Err(anyhow!("three-index factors were not prepared")),
    };
    Ok(MolecularOrbitalAdjoint {
        orbital_energies: correlation.orbital_energies.clone(),
        xc_potential: vec![0.0; orbitals],
        exchange_self_energy: vec![0.0; orbitals],
        integrals: integral_adjoint,
        exchange_only_energy: 1.0,
    })
}

/// Forward correlation on one reference: integrals, then [`rpa_correlation`].
pub(crate) fn rpa_forward(
    packed: &crate::molecule_integrals::PackedAoEri,
    gw_reference: &GwReference,
    windows: &GwOrbitalWindows,
    integrals: GwIntegralSource<'_>,
    factors: Option<&MoFactors>,
    options: &GwGradientOptions,
) -> Result<RpaCorrelation> {
    let backend = integrals.integrals(packed, gw_reference, windows, factors, options)?;
    let coulomb = backend.occupied_virtual_pairs(0, 0)?;
    rpa_correlation(&coulomb, &gw_reference.orbital_energies[0], windows)
}

/// Adds the nuclear-repulsion gradient.
pub(crate) fn with_nuclear_repulsion(
    molecule: &Molecule,
    mut gradient: Vec<[f64; 3]>,
) -> Result<Vec<[f64; 3]>> {
    let nuclear = build_nuclear_repulsion_gradient(molecule)?;
    ensure!(nuclear.len() == gradient.len(), "nuclear-repulsion gradient size");
    for (total, part) in gradient.iter_mut().zip(&nuclear) {
        for axis in 0..3 {
            total[axis] += part[axis];
        }
    }
    Ok(gradient)
}

/// Analytic nuclear gradient of `E_HF + E_c^dRPA` on an RHF reference.
///
/// The window (frozen core / virtuals) is `gw`'s screening window; the
/// correlation integrals come from `integrals` (exact, RI or Cholesky).
pub fn closed_shell_rpa_gradient(
    molecule: &mut Molecule,
    reference: &RhfResult,
    gw: &GwOptions,
    integrals: GwIntegralSource<'_>,
    options: &GwGradientOptions,
) -> Result<RpaGradientResult> {
    let packed = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| anyhow!("the dRPA gradient needs the packed AO ERIs of the SCF"))?;
    let gw_reference = reference_from_restricted_hartree_fock(reference)?;
    let windows = windows_for(reference, gw)?;
    let factors = integrals.factors(&reference.molecular_orbitals, options)?;
    let correlation =
        rpa_forward(packed, &gw_reference, &windows, integrals, factors.as_ref(), options)?;
    let adjoint = rpa_molecular_orbital_adjoint(&correlation, &windows, integrals, factors.as_ref())?;
    let relaxation = rhf_relaxed_gradient(molecule, reference, &adjoint, options)?;
    let gradient = with_nuclear_repulsion(molecule, relaxation.gradient.clone())?;
    let reference_energy = restricted_hartree_fock_reference_energy(reference)?.total();
    Ok(RpaGradientResult {
        reference_energy,
        correlation_energy: correlation.energy,
        total_energy: reference_energy + correlation.energy,
        gradient,
        relaxation,
    })
}
