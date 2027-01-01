//! Canonical orbital relaxation for an objective of `eps` and MO integrals.
//!
//! # The problem
//!
//! A GW or BSE energy is a function of the canonical orbital energies, of MO
//! two-electron integrals, and (Kohn-Sham shift) of orbital diagonals of the
//! semilocal potential and of the exact-exchange operator.  All move with the
//! nuclei through the AO integrals and through the orbitals, `C(x) = C U(x)`.
//! With `S^x`, `F^x` the derivative integrals at fixed `C`:
//!
//! ```text
//! U_pq + U_qp = -S_pq                                   (orthonormality)
//! (eps_a - eps_i) U_ai + sum_bk A_ai,bk U_bk = -B_ai     (Brillouin, CPKS)
//! U_pq (eps_p - eps_q) = -[F_pq - S_pq eps_q + R_pq]     (canonical, oo/vv)
//! A_pq,tk = 4(pq|tk) - a_x [(pt|qk) + (pk|qt)] + 4 (pq|f_xc|tk)
//! ```
//!
//! The objective is not invariant to occupied-occupied or virtual-virtual
//! rotations (a diagonal self-energy singles out individual orbitals), so the
//! canonical conditions are kept and give algebraic multipliers `x_pq`.  One
//! Z-vector solve then removes the virtual-occupied response.
//!
//! # Result
//!
//! ```text
//! dF/dx = sum gamma h^x + sum Delta (mu nu|lambda sigma)^x + sum W S^x
//!       + d tr[(gamma + D^v) V_xc] + [fitted 3-index and metric terms]
//! ```
//!
//! # Integral adjoints
//!
//! * **Dense**: `dF/d(pq|rs)` over every orbital, exact four-centre integrals;
//!   holds `n^4` arrays, small molecules only.
//! * **Packed**: real BSE weights over unordered MO pairs. The orbital
//!   derivative is contracted with one packed AO integral row at a time.
//! * **Fitted**: `dF/d(pq|P)` and `dF/dV_PQ` for `(pq|rs) = (pq|P) V^-1 (P|rs)`;
//!   `n^2 N_aux` arrays.  The reference (SCF) part still uses exact integrals.

pub(super) mod pairs;

use anyhow::{anyhow, bail, ensure, Result};
use ndarray::{s, Array1, Array2, Array3, Array4};

use crate::hamiltonian::hartree_fock::{
    build_fock_matrix_with_exact_exchange_fraction, RhfBasisRepresentation, RhfEriAlgorithm,
    RhfResult,
};
use crate::integrals::ao_to_mo::transform_ao_eri_block;
use crate::integrals::molecular_spherical_basis::MolecularSphericalBasis;
use crate::integrals::one_electron_derivative_contraction::contract_one_electron_derivatives;
use crate::molecule::Molecule;
use crate::molecule_integrals::{CanonicalEriDerivativeDensity, PackedAoEri};
use crate::numeric::krylov::{solve_with_pcg_and_gmres, KrylovOptions};

use super::factorised::ThreeIndexSource;
use super::GwGradientOptions;

/// Largest MO count the dense four-index path accepts.
const DENSE_ORBITAL_LIMIT: usize = 140;

/// Adjoint with respect to factorised integrals `(pq|rs) = T V^-1 T^T`.
pub(crate) struct FittedIntegralAdjoint<'a> {
    pub source: ThreeIndexSource<'a>,
    /// Raw MO three-centre integrals `(pq|P)`, every orbital pair.
    pub raw: Array3<f64>,
    /// `dF/d(pq|P)`.
    pub three_center: Array3<f64>,
    /// `dF/dV_PQ`.
    pub metric: Array2<f64>,
}

/// The two-electron-integral part of the adjoint.
pub(crate) enum IntegralAdjoint<'a> {
    /// `dF/d(pq|rs)`, ordered positions over every orbital.
    Dense(Array4<f64>),
    /// Symmetric derivative with respect to the real MO pair matrix.
    Packed(Array2<f64>),
    Fitted(FittedIntegralAdjoint<'a>),
    /// Already contracted by a post-SCF model with more than one fitting
    /// basis. Rotation is the coefficient of U in dC=C U. Explicit overlap
    /// uses full AO indices and explicit nuclear terms are in Eh/bohr.
    #[cfg(feature = "libxc")]
    Contracted {
        rotation: &'a Array2<f64>,
        overlap: &'a Array2<f64>,
        explicit: &'a [[f64; 3]],
    },
}

/// Adjoint of an objective with respect to its canonical-orbital primitives.
pub(crate) struct MolecularOrbitalAdjoint<'a> {
    /// `dF/d eps_p` for every orbital (`eps_p = F_pp`, the full Fock matrix).
    pub orbital_energies: Vec<f64>,
    /// `dF/d <p|V_xc|p>`: the semilocal potential alone. Zero for HF.
    pub xc_potential: Vec<f64>,
    /// `dF/d Sig_x(p)`, `Sig_x(p) = <p|-K[D]/2|p> = -sum_k (pk|pk)`.
    pub exchange_self_energy: Vec<f64>,
    pub integrals: IntegralAdjoint<'a>,
    /// Weight `c` of `c E_EXX[D]`, the Hartree-Fock energy expression
    /// (electronic part) evaluated with the reference density. The nuclear
    /// repulsion is not included.
    pub exchange_only_energy: f64,
}

impl MolecularOrbitalAdjoint<'static> {
    /// A zero adjoint with a dense integral part.
    pub(crate) fn zeros(orbitals: usize) -> Self {
        Self {
            orbital_energies: vec![0.0; orbitals],
            xc_potential: vec![0.0; orbitals],
            exchange_self_energy: vec![0.0; orbitals],
            integrals: IntegralAdjoint::Dense(Array4::zeros((
                orbitals, orbitals, orbitals, orbitals,
            ))),
            exchange_only_energy: 0.0,
        }
    }
}

impl MolecularOrbitalAdjoint<'_> {
    /// The dense integral adjoint; panics on a fitted one.
    pub(crate) fn dense_mut(&mut self) -> &mut Array4<f64> {
        match &mut self.integrals {
            IntegralAdjoint::Dense(tensor) => tensor,
            _ => panic!("the integral adjoint is not dense"),
        }
    }
}

/// The semilocal exchange-correlation pieces a Kohn-Sham reference adds.
pub(crate) trait ExchangeCorrelationResponse {
    /// `f_xc[D]`: the change of `V_xc` for a total AO density direction `D`.
    fn kernel(&self, direction: &Array2<f64>) -> Result<Array2<f64>>;
    /// Full geometric derivative of `tr(P V_xc)` at fixed `P` and fixed AO
    /// ground-state density, Becke weight derivatives included.
    fn potential_gradient(
        &self,
        molecule: &Molecule,
        density: &Array2<f64>,
    ) -> Result<Vec<[f64; 3]>>;
    /// `V_xc` in the AO basis (semilocal part only).
    fn potential_matrix(&self) -> &Array2<f64>;
}

/// The converged mean-field reference the orbitals relax around.
pub(crate) struct ReferenceModel<'a> {
    pub coefficients: &'a Array2<f64>,
    pub orbital_energies: &'a [f64],
    pub occupied: usize,
    /// Total (spin-summed) AO density.
    pub density: &'a Array2<f64>,
    pub packed: &'a PackedAoEri,
    pub representation: RhfBasisRepresentation,
    /// Exact-exchange fraction: one for Hartree-Fock, zero for PBE.
    pub exact_exchange: f64,
    pub xc: Option<&'a dyn ExchangeCorrelationResponse>,
}

impl ReferenceModel<'_> {
    /// `J(D) - (a/2) K(D)` for a total AO density `D`.
    fn coulomb_exchange(&self, density: &Array2<f64>, fraction: f64) -> Result<Array2<f64>> {
        let nao = density.nrows();
        build_fock_matrix_with_exact_exchange_fraction(
            &Array2::<f64>::zeros((nao, nao)),
            density,
            self.packed,
            fraction,
        )
    }

    /// `-K(D)/2`.
    fn exchange_operator(&self, density: &Array2<f64>) -> Result<Array2<f64>> {
        Ok(self.coulomb_exchange(density, 1.0)? - self.coulomb_exchange(density, 0.0)?)
    }

    /// `G(D) = J(D) - (a_x/2) K(D) + f_xc[D]`, the reference's response.
    fn response(&self, density: &Array2<f64>) -> Result<Array2<f64>> {
        let mut operator = self.coulomb_exchange(density, self.exact_exchange)?;
        if let Some(xc) = self.xc {
            operator += &xc.kernel(density)?;
        }
        Ok(operator)
    }

    /// The orbital Hessian `(eps_a - eps_i) z + [C_v^T G(D) C_o]`, with
    /// `D = 2 (C_v z C_o^T + C_o z^T C_v^T)`.
    fn apply_hessian(&self, trial: &Array2<f64>) -> Result<Array2<f64>> {
        let occupied = self.occupied;
        let orbitals = self.coefficients.ncols();
        let c_occ = self.coefficients.slice(s![.., 0..occupied]);
        let c_vir = self.coefficients.slice(s![.., occupied..orbitals]);
        let half = c_vir.dot(trial).dot(&c_occ.t());
        let density = (&half + &half.t()) * 2.0;
        let response = self.response(&density)?;
        let mut sigma = c_vir.t().dot(&response).dot(&c_occ);
        for a in 0..orbitals - occupied {
            for i in 0..occupied {
                sigma[(a, i)] += (self.orbital_energies[occupied + a] - self.orbital_energies[i])
                    * trial[(a, i)];
            }
        }
        Ok(sigma)
    }
}

/// Nuclear gradient of the objective plus solver diagnostics.
#[derive(Clone, Debug)]
pub struct RelaxedGradient {
    /// `dF/dR`, hartree per bohr, one row per atom.
    pub gradient: Vec<[f64; 3]>,
    /// Spin-summed AO derivative of this objective with respect to the
    /// core Hamiltonian, in the reference basis. For a BSE excitation
    /// this is the relaxed *difference* density. Add the ground density
    /// before forming a total permanent dipole for a frequency stencil.
    pub core_derivative: Array2<f64>,
    pub z_vector_iterations: usize,
    pub z_vector_norm: f64,
    /// Largest `|N_pq - N_qp|` over orbital pairs treated as degenerate. It
    /// must be small: otherwise the objective is not differentiable there.
    pub degenerate_rotation_residual: f64,
}

/// The reference model of a converged RHF result.
pub(crate) fn rhf_model(reference: &RhfResult) -> Result<ReferenceModel<'_>> {
    let packed = reference
        .packed_ao_electron_repulsion_integrals
        .as_ref()
        .ok_or_else(|| {
            anyhow!(
                "the GW gradient's orbital relaxation needs the packed AO ERIs of the SCF; \
                 re-run the reference with stored exact integrals"
            )
        })?;
    Ok(ReferenceModel {
        coefficients: &reference.molecular_orbitals,
        orbital_energies: &reference.orbital_energies,
        occupied: reference.occupied_orbitals,
        density: &reference.density,
        packed,
        representation: reference.basis_representation,
        exact_exchange: 1.0,
        xc: None,
    })
}

/// Turns an MO-level adjoint into a nuclear gradient, RHF reference.
pub(crate) fn rhf_relaxed_gradient(
    molecule: &mut Molecule,
    reference: &RhfResult,
    adjoint: &MolecularOrbitalAdjoint<'_>,
    options: &GwGradientOptions,
) -> Result<RelaxedGradient> {
    relaxed_gradient(molecule, &rhf_model(reference)?, adjoint, options)
}

/// Turns an MO-level adjoint into a nuclear gradient for any closed-shell
/// (hybrid) Kohn-Sham or Hartree-Fock reference. The contracted route
/// accepts preassembled orbital rotations, overlap and explicit nuclear
/// gradients from independent auxiliary fits. It shares the canonical
/// multipliers, one Z-vector equation and the exact reference derivatives
/// with the dense and single-fit routes. Returns the electronic derivative
/// in hartree/bohr. The caller adds nuclear repulsion with its energy weight.
pub(crate) fn relaxed_gradient(
    molecule: &mut Molecule,
    model: &ReferenceModel<'_>,
    adjoint: &MolecularOrbitalAdjoint<'_>,
    options: &GwGradientOptions,
) -> Result<RelaxedGradient> {
    relaxed_gradient_with_local(molecule, model, adjoint, options, None)
}

/// Add the coefficient derivative of a separate optical kernel before
/// the canonical rotations and Z solve. Its explicit, fixed-orbital
/// quadrature response belongs to the final gradient exactly once.
pub(super) fn relaxed_gradient_with_local(
    molecule: &mut Molecule,
    model: &ReferenceModel<'_>,
    adjoint: &MolecularOrbitalAdjoint<'_>,
    options: &GwGradientOptions,
    local: Option<&super::optical::Local>,
) -> Result<RelaxedGradient> {
    let coefficients = model.coefficients;
    let (_, orbitals) = coefficients.dim();
    let occupied = model.occupied;
    let virtuals = orbitals - occupied;
    let energies = model.orbital_energies;
    ensure!(
        adjoint.orbital_energies.len() == orbitals,
        "orbital-energy adjoint size"
    );
    ensure!(
        adjoint.xc_potential.len() == orbitals,
        "XC-potential adjoint size"
    );
    ensure!(
        adjoint.exchange_self_energy.len() == orbitals,
        "exchange adjoint size"
    );
    let has_xc_adjoint = adjoint.xc_potential.iter().any(|value| *value != 0.0);
    let has_exchange_adjoint = adjoint
        .exchange_self_energy
        .iter()
        .any(|value| *value != 0.0);
    ensure!(
        model.xc.is_some() || !has_xc_adjoint,
        "an XC-potential adjoint needs a Kohn-Sham reference"
    );
    molecule.flatten_atom_orbital_info_for_hamiltonian();

    let to_mo = |ao: &Array2<f64>| coefficients.t().dot(ao).dot(coefficients);
    let to_ao = |mo: &Array2<f64>| coefficients.dot(mo).dot(&coefficients.t());
    let diagonal_ao = |values: &[f64]| to_ao(&Array2::from_diag(&Array1::from(values.to_vec())));
    let response_mo =
        |mo: &Array2<f64>| -> Result<Array2<f64>> { Ok(to_mo(&model.response(&to_ao(mo))?)) };

    // N_tp: coefficient of U_tp in dF, first from the integrals.
    let mut packed_two_particle = None;
    let (mut n, dense_two_particle) = match &adjoint.integrals {
        IntegralAdjoint::Packed(weights) => {
            let (rotation, ao) = pairs::back_transform(coefficients, model.packed, weights)?;
            packed_two_particle = Some(ao);
            (rotation, None)
        }
        IntegralAdjoint::Dense(tensor) => {
            ensure!(
                orbitals <= DENSE_ORBITAL_LIMIT,
                "the dense four-centre GW gradient holds the full MO integral tensor; \
                 {orbitals} orbitals exceed the limit of {DENSE_ORBITAL_LIMIT}"
            );
            ensure!(
                tensor.dim() == (orbitals, orbitals, orbitals, orbitals),
                "two-electron adjoint size"
            );
            let symmetric = symmetrise_eightfold(tensor);
            let mo_eri = transform_ao_eri_block(
                model.packed,
                coefficients,
                0..orbitals,
                0..orbitals,
                0..orbitals,
                0..orbitals,
            )?;
            let cube = orbitals * orbitals * orbitals;
            let eri_matrix = mo_eri
                .view()
                .into_shape((orbitals, cube))
                .map_err(|error| anyhow!("MO ERI reshape: {error}"))?;
            let adjoint_matrix = symmetric
                .view()
                .into_shape((orbitals, cube))
                .map_err(|error| anyhow!("adjoint reshape: {error}"))?;
            let n = eri_matrix.dot(&adjoint_matrix.t()) * 4.0;
            (n, Some(back_transform(&symmetric, coefficients)?))
        }
        IntegralAdjoint::Fitted(fitted) => (fitted_rotation(fitted, orbitals)?, None),
        #[cfg(feature = "libxc")]
        IntegralAdjoint::Contracted {
            rotation,
            overlap,
            explicit,
        } => {
            ensure!(
                rotation.dim() == (orbitals, orbitals),
                "contracted MO rotation dimensions"
            );
            ensure!(
                overlap.dim() == model.density.dim(),
                "contracted overlap dimensions"
            );
            ensure!(
                explicit.len() == molecule.atom.len(),
                "contracted nuclear gradient dimensions"
            );
            ((*rotation).clone(), None)
        }
    };

    if let Some(b) = local {
        n += &b.rotation;
    }
    // eps_p = F_pp: density response (virtual-occupied part) and U_pp.
    let eps_bar = &adjoint.orbital_energies;
    let g_eps = response_mo(&Array2::from_diag(&Array1::from(eps_bar.clone())))?;
    for b in occupied..orbitals {
        for k in 0..occupied {
            n[(b, k)] += 4.0 * g_eps[(b, k)];
        }
    }
    for p in 0..orbitals {
        n[(p, p)] += 2.0 * eps_bar[p] * energies[p];
    }

    // Diagonals of an operator O[D] (V_xc or -K[D]/2): orbital rotation,
    // since O is not diagonal, and the response O'[dD] of the density.
    let mut operator_response_oo = Array2::<f64>::zeros((orbitals, orbitals));
    let xc_bar = &adjoint.xc_potential;
    let xc_density_ao = diagonal_ao(xc_bar);
    if let (Some(xc), true) = (model.xc, has_xc_adjoint) {
        let potential_mo = to_mo(xc.potential_matrix());
        let kernel_mo = to_mo(&xc.kernel(&xc_density_ao)?);
        add_operator_diagonal_terms(
            &mut n,
            &mut operator_response_oo,
            xc_bar,
            &potential_mo,
            &kernel_mo,
            occupied,
        );
    }
    let x_bar = &adjoint.exchange_self_energy;
    let exchange_density_ao = diagonal_ao(x_bar);
    if has_exchange_adjoint {
        let operator_mo = to_mo(&model.exchange_operator(model.density)?);
        let response = to_mo(&model.exchange_operator(&exchange_density_ao)?);
        add_operator_diagonal_terms(
            &mut n,
            &mut operator_response_oo,
            x_bar,
            &operator_mo,
            &response,
            occupied,
        );
    }

    // c E_EXX[D]: dE = tr(F_HF[D] dD), D = 2 C_o C_o^T, so N_ti = 4 c F_HF,ti
    // for occupied i, with F_HF = F - V_xc + (1 - a_x)(-K[D]/2) in the MO basis.
    let exx_weight = adjoint.exchange_only_energy;
    if exx_weight != 0.0 {
        let mut fock_hf =
            to_mo(&model.exchange_operator(model.density)?) * (1.0 - model.exact_exchange);
        if let Some(xc) = model.xc {
            fock_hf -= &to_mo(xc.potential_matrix());
        }
        for p in 0..orbitals {
            fock_hf[(p, p)] += energies[p];
        }
        for t in 0..orbitals {
            for i in 0..occupied {
                n[(t, i)] += 4.0 * exx_weight * fock_hf[(t, i)];
            }
        }
    }

    // Canonical oo/vv multipliers.
    let mut x = Array2::<f64>::zeros((orbitals, orbitals));
    let mut degenerate_residual: f64 = 0.0;
    for (start, end) in [(0, occupied), (occupied, orbitals)] {
        for p in start..end {
            for q in start..end {
                if p == q {
                    continue;
                }
                let antisymmetric = n[(p, q)] - n[(q, p)];
                let separation = energies[p] - energies[q];
                if separation.abs() < options.degeneracy_tolerance {
                    degenerate_residual = degenerate_residual.max(antisymmetric.abs());
                } else {
                    x[(p, q)] = antisymmetric / separation;
                }
            }
        }
    }

    // Z-vector right-hand side.
    let gamma_x = x.mapv(|value| -0.5 * value);
    let g_x = response_mo(&gamma_x)?;
    let mut rhs = Array2::<f64>::zeros((virtuals, occupied));
    for a in 0..virtuals {
        for i in 0..occupied {
            let b = occupied + a;
            rhs[(a, i)] = n[(b, i)] - n[(i, b)] + 4.0 * g_x[(b, i)];
        }
    }
    let diagonal: Vec<f64> = (0..virtuals)
        .flat_map(|a| (0..occupied).map(move |i| (a, i)))
        .map(|(a, i)| energies[occupied + a] - energies[i])
        .collect();
    let solution = solve_with_pcg_and_gmres(
        rhs.as_slice()
            .ok_or_else(|| anyhow!("Z-vector source is not contiguous"))?,
        &diagonal,
        options.z_preconditioner_floor,
        KrylovOptions {
            maximum_iterations: options.z_maximum_iterations,
            relative_tolerance: options.z_relative_tolerance,
            maximum_tolerance: options.z_maximum_tolerance,
            gmres_restart: options.z_gmres_restart,
        },
        |trial| {
            let trial = Array2::from_shape_vec((virtuals, occupied), trial.to_vec())
                .map_err(|error| anyhow!("Z-vector trial shape: {error}"))?;
            Ok(model.apply_hessian(&trial)?.into_raw_vec())
        },
    )?;
    if solution.report.relative_residual >= options.z_relative_tolerance
        || solution.report.maximum_residual >= options.z_maximum_tolerance
    {
        bail!(
            "GW-gradient Z-vector did not converge: relative residual {:.3e}, maximum {:.3e}",
            solution.report.relative_residual,
            solution.report.maximum_residual
        );
    }
    let z = Array2::from_shape_vec((virtuals, occupied), solution.vector)
        .map_err(|error| anyhow!("Z-vector shape: {error}"))?;
    let z_norm = z.iter().map(|v| v * v).sum::<f64>().sqrt();

    // Relaxed one-particle density.
    let mut gamma = gamma_x.clone();
    for p in 0..orbitals {
        gamma[(p, p)] = eps_bar[p];
    }
    for a in 0..virtuals {
        for i in 0..occupied {
            gamma[(occupied + a, i)] = -0.5 * z[(a, i)];
            gamma[(i, occupied + a)] = -0.5 * z[(a, i)];
        }
    }

    // Energy-weighted density.
    let mut w = Array2::<f64>::zeros((orbitals, orbitals));
    for (start, end) in [(0, occupied), (occupied, orbitals)] {
        for p in start..end {
            for q in start..end {
                if p == q {
                    w[(p, p)] = -0.5 * n[(p, p)];
                } else {
                    w[(p, q)] =
                        0.25 * (x[(p, q)] * (energies[p] + energies[q]) - n[(p, q)] - n[(q, p)]);
                }
            }
        }
    }
    for a in 0..virtuals {
        for i in 0..occupied {
            let value = 0.5 * (-n[(i, occupied + a)] + z[(a, i)] * energies[i]);
            w[(occupied + a, i)] = value;
            w[(i, occupied + a)] = value;
        }
    }
    let g_gamma = response_mo(&gamma)?;
    for l in 0..occupied {
        for k in 0..occupied {
            w[(l, k)] -= 2.0 * (g_gamma[(l, k)] + operator_response_oo[(l, k)]);
        }
    }

    let gamma_ao = to_ao(&gamma);
    let w_ao = to_ao(&w);
    #[cfg(feature = "libxc")]
    let w_ao = match &adjoint.integrals {
        IntegralAdjoint::Contracted { overlap, .. } => w_ao + *overlap,
        _ => w_ao,
    };

    let spherical = model.representation == RhfBasisRepresentation::Spherical;
    // The explicit core-Hamiltonian derivative of c E_EXX[D] is c tr(D h^x).
    let gamma_core_ao = &gamma_ao + &(model.density * exx_weight);
    let (gamma_cartesian, w_cartesian) = if spherical {
        let basis = MolecularSphericalBasis::new(molecule);
        (
            basis.back_transform_density(&gamma_core_ao)?,
            basis.back_transform_density(&w_ao)?,
        )
    } else {
        (gamma_core_ao.clone(), w_ao.clone())
    };
    let one_electron = contract_one_electron_derivatives(molecule, &gamma_cartesian, &w_cartesian)?;

    let density = EffectiveTwoParticleDensity {
        two_particle: dense_two_particle.as_ref(),
        packed: packed_two_particle.as_ref(),
        gamma: &gamma_ao,
        exchange_density: &exchange_density_ao,
        reference_density: model.density,
        exact_exchange: model.exact_exchange,
        exchange_only_energy: exx_weight,
    };
    let mut engine = match options.eri_algorithm {
        RhfEriAlgorithm::ObaraSaika => molecule.prepare_obara_saika_integrals(
            options.eri_screening_tolerance,
            options.eri_shell_screening,
        ),
        RhfEriAlgorithm::McMurchieDavidson | RhfEriAlgorithm::HybridObaraSaika => molecule
            .prepare_hybrid_obara_saika_integrals(
                options.eri_screening_tolerance,
                options.eri_shell_screening,
            ),
    };
    let atoms = molecule.atom.len();
    let two_electron = if spherical {
        engine.build_direct_two_electron_gradient_spherical_with_density(&density, atoms)?
    } else {
        engine.build_direct_two_electron_gradient_with_density(&density, atoms)?
    };
    let fitted = match &adjoint.integrals {
        IntegralAdjoint::Fitted(fitted) => {
            fitted_derivative(molecule, model, fitted, coefficients, options)?
        }
        IntegralAdjoint::Dense(_) | IntegralAdjoint::Packed(_) => vec![[0.0; 3]; atoms],
        #[cfg(feature = "libxc")]
        IntegralAdjoint::Contracted { explicit, .. } => explicit.to_vec(),
    };
    let exchange_correlation = match model.xc {
        Some(xc) => xc.potential_gradient(molecule, &(&gamma_ao + &xc_density_ao))?,
        None => vec![[0.0; 3]; atoms],
    };

    let mut gradient = vec![[0.0; 3]; atoms];
    for atom in 0..atoms {
        for axis in 0..3 {
            gradient[atom][axis] = one_electron.core_gradient[atom][axis]
                + one_electron.overlap_gradient[atom][axis]
                + two_electron[atom][axis]
                + fitted[atom][axis]
                + exchange_correlation[atom][axis];
        }
    }
    if let Some(b) = local {
        b.add_explicit(&mut gradient);
    }
    Ok(RelaxedGradient {
        gradient,
        core_derivative: gamma_core_ao,
        z_vector_iterations: solution.report.iterations,
        z_vector_norm: z_norm,
        degenerate_rotation_residual: degenerate_residual,
    })
}

/// Rotation and response terms of `sum_p w_p <p|O[D]|p>`.
///
/// `operator_mo` is `O` in the MO basis, `response_mo` is `O'[D^w]` with
/// `D^w = sum_p w_p |p><p|` (linear and symmetric in its argument).
fn add_operator_diagonal_terms(
    n: &mut Array2<f64>,
    response_oo: &mut Array2<f64>,
    weights: &[f64],
    operator_mo: &Array2<f64>,
    response_mo: &Array2<f64>,
    occupied: usize,
) {
    let orbitals = weights.len();
    for t in 0..orbitals {
        for p in 0..orbitals {
            n[(t, p)] += 2.0 * weights[p] * operator_mo[(t, p)];
        }
    }
    for b in occupied..orbitals {
        for k in 0..occupied {
            n[(b, k)] += 4.0 * response_mo[(b, k)];
        }
    }
    for l in 0..occupied {
        for k in 0..occupied {
            response_oo[(l, k)] += response_mo[(l, k)];
        }
    }
}

/// `N_tp = sum_{q,P} (pq|P)-adjoint symmetrised times (tq|P)`.
fn fitted_rotation(fitted: &FittedIntegralAdjoint<'_>, orbitals: usize) -> Result<Array2<f64>> {
    let naux = fitted.metric.nrows();
    ensure!(
        fitted.raw.dim() == (orbitals, orbitals, naux)
            && fitted.three_center.dim() == (orbitals, orbitals, naux),
        "fitted integral adjoint size"
    );
    // Each row of N only needs one slab of symmetrised weights. At most
    // 2 MiB (or one orbital) per slab instead of two n^2 Naux temporaries.
    let width = orbitals * naux;
    let raw = fitted
        .raw
        .view()
        .into_shape((orbitals, width))
        .map_err(|error| anyhow!("raw three-centre reshape: {error}"))?;
    let rows = ((256 * 1024) / width.max(1)).max(1);
    let mut rotation = Array2::zeros((orbitals, orbitals));
    for first in (0..orbitals).step_by(rows) {
        let last = (first + rows).min(orbitals);
        let mut slab = Array3::zeros((last - first, orbitals, naux));
        slab.assign(&fitted.three_center.slice(s![first..last, .., ..]));
        slab += &fitted
            .three_center
            .slice(s![.., first..last, ..])
            .permuted_axes([1, 0, 2]);
        let bar = slab.into_shape((last - first, width))?;
        ndarray::linalg::general_mat_mul(
            1.,
            &raw,
            &bar.t(),
            0.,
            &mut rotation.slice_mut(s![.., first..last]),
        );
    }
    Ok(rotation)
}

/// Contracts the fitted adjoints with the factorisation's derivative integrals.
fn fitted_derivative(
    molecule: &mut Molecule,
    model: &ReferenceModel<'_>,
    fitted: &FittedIntegralAdjoint<'_>,
    coefficients: &Array2<f64>,
    options: &GwGradientOptions,
) -> Result<Vec<[f64; 3]>> {
    let nao = coefficients.nrows();
    let naux = fitted.metric.nrows();
    let mut packed = Array2::<f64>::zeros((nao * (nao + 1) / 2, naux));
    for auxiliary in 0..naux {
        let mo = fitted.three_center.slice(s![.., .., auxiliary]);
        let ao = coefficients.dot(&mo).dot(&coefficients.t());
        for mu in 0..nao {
            for nu in 0..=mu {
                let value = if mu == nu {
                    ao[(mu, mu)]
                } else {
                    ao[(mu, nu)] + ao[(nu, mu)]
                };
                packed[(mu * (mu + 1) / 2 + nu, auxiliary)] = value;
            }
        }
    }
    let metric = 0.5 * (&fitted.metric + &fitted.metric.t());
    fitted
        .source
        .derivative(molecule, model.representation, &packed, &metric, options)
}

/// Average over the eight real-orbital index permutations of `(pq|rs)`.
fn symmetrise_eightfold(tensor: &Array4<f64>) -> Array4<f64> {
    let n = tensor.dim().0;
    let mut out = Array4::<f64>::zeros(tensor.dim());
    for p in 0..n {
        for q in 0..n {
            for r in 0..n {
                for s in 0..n {
                    out[(p, q, r, s)] = 0.125
                        * (tensor[(p, q, r, s)]
                            + tensor[(q, p, r, s)]
                            + tensor[(p, q, s, r)]
                            + tensor[(q, p, s, r)]
                            + tensor[(r, s, p, q)]
                            + tensor[(s, r, p, q)]
                            + tensor[(r, s, q, p)]
                            + tensor[(s, r, q, p)]);
                }
            }
        }
    }
    out
}

/// `Gamma_{mu nu lambda sigma} = sum C C C C Ibar_{pqrs}`.
fn back_transform(tensor: &Array4<f64>, coefficients: &Array2<f64>) -> Result<Array4<f64>> {
    let aos = coefficients.nrows();
    let mut current = tensor.clone().into_dyn();
    // Each pass transforms the leading index and moves it to the end.
    for _ in 0..4 {
        let shape = current.shape().to_vec();
        let lead = shape[0];
        let rest: usize = shape[1..].iter().product();
        let matrix = current
            .into_shape((lead, rest))
            .map_err(|error| anyhow!("back-transform reshape: {error}"))?;
        let transformed = matrix.t().dot(&coefficients.t()); // rest x aos
        let mut new_shape = shape[1..].to_vec();
        new_shape.push(aos);
        current = transformed
            .as_standard_layout()
            .to_owned()
            .into_shape(new_shape)
            .map_err(|error| anyhow!("back-transform reshape: {error}"))?
            .into_dyn();
    }
    current
        .into_dimensionality::<ndarray::Ix4>()
        .map_err(|error| anyhow!("back-transform dimension: {error}"))
}

/// Ordered effective two-particle density for the four-centre derivative
/// engine: the dense integral adjoint (if any), the relaxed density against
/// the reference density with the reference's exchange fraction, and the
/// `Sig_x` diagonal adjoint against the reference density (exchange only).
struct EffectiveTwoParticleDensity<'a> {
    two_particle: Option<&'a Array4<f64>>,
    packed: Option<&'a pairs::QuartetWeights>,
    gamma: &'a Array2<f64>,
    exchange_density: &'a Array2<f64>,
    reference_density: &'a Array2<f64>,
    exact_exchange: f64,
    /// `c` of `c E_EXX[D]`: adds `c (D D/2 - D D/4 exchange)`.
    exchange_only_energy: f64,
}

impl EffectiveTwoParticleDensity<'_> {
    #[inline]
    fn ordered(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let dense = self
            .two_particle
            .map_or(0.0, |tensor| tensor[(mu, nu, lambda, sigma)]);
        let d = self.reference_density;
        let c = self.exchange_only_energy;
        dense + (self.gamma[(mu, nu)] + 0.5 * c * d[(mu, nu)]) * d[(lambda, sigma)]
            - 0.5
                * (self.exact_exchange * self.gamma[(mu, lambda)]
                    + self.exchange_density[(mu, lambda)]
                    + 0.5 * c * d[(mu, lambda)])
                * d[(nu, sigma)]
    }
}

impl CanonicalEriDerivativeDensity for EffectiveTwoParticleDensity<'_> {
    fn canonical_coefficient(&self, mu: usize, nu: usize, lambda: usize, sigma: usize) -> f64 {
        let permutations = [
            [mu, nu, lambda, sigma],
            [nu, mu, lambda, sigma],
            [mu, nu, sigma, lambda],
            [nu, mu, sigma, lambda],
            [lambda, sigma, mu, nu],
            [sigma, lambda, mu, nu],
            [lambda, sigma, nu, mu],
            [sigma, lambda, nu, mu],
        ];
        let mut seen = [[usize::MAX; 4]; 8];
        let mut count = 0;
        // Packed BSE weights already include the full permutation sum.
        let mut total = self.packed.map_or(0.0, |w| w.get(mu, nu, lambda, sigma));
        for permutation in permutations {
            if seen[..count].contains(&permutation) {
                continue;
            }
            seen[count] = permutation;
            count += 1;
            let [a, b, c, d] = permutation;
            total += self.ordered(a, b, c, d);
        }
        total
    }

    fn canonical_coefficient_with_pair_indices(
        &self,
        _pair_ab: usize,
        _pair_cd: usize,
        mu: usize,
        nu: usize,
        lambda: usize,
        sigma: usize,
    ) -> f64 {
        self.canonical_coefficient(mu, nu, lambda, sigma)
    }
}
