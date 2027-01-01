//! The reference an adiabatic-connection (AC) calculation starts from.
//!
//! # Nothing is re-derived here
//!
//! The AC working equations need natural active orbitals (diagonal active
//! `gamma`, so the ERPA metric is diagonal) and semicanonical inactive and
//! virtual orbitals (diagonal inactive/virtual blocks of `f = F^I + F^A`, the
//! Dyall zeroth-order Hamiltonian). Behemoth's CASSCF already delivers exactly
//! that: `casscf::canonicalise` (on by default) rotates the active orbitals to
//! natural orbitals, **re-solves the CI** in them so `rdms` and `ci_vectors`
//! refer to them, diagonalises the inactive and virtual blocks of
//! `F^I + F^A[gamma]`, and stores the diagonal as `orbital_energies` -- the same
//! Dyall ingredients SC-NEVPT2 is built on. This file therefore only *reads* a
//! canonicalised [`CasscfResult`], checks that it is what the AC equations
//! assume, and takes `F^I` and `F^A` from `casscf::orbital_gradient`.
//!
//! # Conventions (shared by the whole `ac` module)
//!
//! * spin-summed densities as everywhere in Behemoth:
//!   `gamma_pq = <E_pq>`, `Gamma_pqrs = <E_pq E_rs> - delta_qr gamma_ps`,
//!   `E = sum h gamma + 1/2 sum (pq|rs) Gamma` (chemists' integrals);
//! * **per-spin** natural occupations `n_p = gamma_pp / 2` in `[0, 1]`
//!   (`n = 1` inactive, `n = 0` virtual), the convention of the AC papers;
//! * the active cumulant `Lambda = Gamma - Gamma^MF[gamma]` with
//!   `Gamma^MF_pqrs = gamma_pq gamma_rs - 1/2 gamma_ps gamma_rq`: for a CAS
//!   product reference the full-space 2-RDM is exactly `Gamma^MF` outside the
//!   all-active block (see `rdm_completion`), so `Lambda` carries everything
//!   genuinely correlated.

use anyhow::{ensure, Result};
use ndarray::{Array2, Array4};

use crate::correlation::casscf::integral_source::CasscfIntegralSource;
use crate::correlation::casscf::{orbital_gradient, CasscfResult, OrbitalGradientInput};
use crate::hamiltonian::hartree_fock::RhfResult;

/// Largest `<S^2>` accepted as a singlet. The present AC equations are the
/// spin-adapted singlet ones; open shells need their own spin blocks.
pub(super) const SINGLET_SPIN_TOLERANCE: f64 = 1.0e-6;

/// Largest off-diagonal active `gamma_tu` accepted as "natural orbitals". A
/// canonicalised CASSCF re-solves the CI in its natural orbitals, so what is
/// left is the CI convergence of that re-solve (1e-6 is typical at the default
/// adaptive CI tolerance, 1e-12 with a tight Davidson). The AC formulas take
/// `gamma` as diagonal, so the residual is an error of that order and is
/// reported in [`AcReference::natural_orbital_residual`]; only something as
/// large as this bound -- a record that was not canonicalised -- is refused.
const NATURAL_ORBITAL_TOLERANCE: f64 = 1.0e-4;

/// How the orbitals of an [`AcReference`] carry spin.
///
/// `SpinFree`: spatial orbitals of a singlet; densities spin-summed
/// (`gamma_pp = 2 n_p`), mean-field completion `gamma gamma - 1/2 gamma gamma`,
/// kernels built from `E_pq` (`A = D/2`). `SpinOrbital`: every orbital is a
/// spin orbital (`spin` says which); `gamma_pp = n_p`, completion
/// `gamma gamma - gamma gamma`, kernels from `a+_p a_q` (`A = D`), any
/// multiplicity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpinConvention {
    SpinFree,
    SpinOrbital,
}

impl SpinConvention {
    /// `gamma_pp / n_p`.
    pub fn occupation_scale(self) -> f64 {
        match self {
            Self::SpinFree => 2.0,
            Self::SpinOrbital => 1.0,
        }
    }
    /// Coefficient of the exchange term of the mean-field 2-RDM completion.
    pub fn exchange_factor(self) -> f64 {
        match self {
            Self::SpinFree => 0.5,
            Self::SpinOrbital => 1.0,
        }
    }
    /// `A = scale D`, `B = -scale D'` for the ERPA matrices from the double
    /// commutator `D` (spin-summed `E_pq` carry the 1/2).
    pub fn density_scale(self) -> f64 {
        match self {
            Self::SpinFree => 0.5,
            Self::SpinOrbital => 1.0,
        }
    }
    /// Factor of the AC energy expression `W = scale Tr{(G - G0) g}'`, absorbed
    /// into `D = sqrt(scale m) L` (the singlet pair carries both spins).
    pub fn energy_scale(self) -> f64 {
        match self {
            Self::SpinFree => 1.0,
            Self::SpinOrbital => 0.5,
        }
    }
}

/// A CASSCF/CASCI (or Hartree-Fock) reference in the basis the AC equations need.
#[derive(Debug, Clone)]
pub struct AcReference {
    /// AO x MO coefficients, exactly those of the canonicalised CASSCF record.
    pub orbitals: Array2<f64>,
    /// MO indices of the doubly occupied (inactive) orbitals.
    pub inactive: Vec<usize>,
    /// MO indices of the active orbitals (natural orbitals, CASSCF order).
    pub active: Vec<usize>,
    /// MO indices of the empty (virtual) orbitals.
    pub virtual_orbitals: Vec<usize>,
    /// Per-spin natural occupation of every MO, `n_p in [0, 1]`.
    pub occupations: Vec<f64>,
    /// Active spin-summed two-particle density, indexed by position in
    /// `active` (`Gamma_tuvw`, Behemoth convention) -- the CASSCF record's own.
    pub active_two_rdm: Array4<f64>,
    /// Active cumulant `Lambda_tuvw = Gamma_tuvw - Gamma^MF_tuvw`.
    pub active_cumulant: Array4<f64>,
    /// `f = F^I + F^A` in the MO basis (`casscf::orbital_gradient`).
    pub fock: Array2<f64>,
    /// Inactive Fock `F^I` in the MO basis. Its active block is the one-body
    /// part of the Dyall active Hamiltonian.
    pub inactive_fock: Array2<f64>,
    /// Generalised Fock `F_mn = sum_q h_nq gamma_mq + sum_qrs (nq|rs) Gamma_mqrs`
    /// (`casscf::orbital_gradient`; row = the density index). Its active block
    /// is the EKT matrix the alpha = 0 ERPA blocks are built from.
    pub generalised_fock: Array2<f64>,
    /// Bare core Hamiltonian in the MO basis.
    pub core_hamiltonian: Array2<f64>,
    /// Energy of the reference state (CASSCF/CASCI root or RHF), with nuclei.
    pub reference_energy: f64,
    /// Number of electrons.
    pub electrons: usize,
    /// Largest `|f_ia|` between an inactive and a virtual orbital. The Dyall
    /// reference is an eigenfunction of `H^(0)` only if this vanishes, which a
    /// converged CASSCF guarantees (it is part of the orbital gradient); a
    /// CASCI on other orbitals does not.
    pub inactive_virtual_coupling: f64,
    /// Largest off-diagonal element inside the inactive and inside the virtual
    /// block of `f` (zero for semicanonical orbitals; non-zero e.g. between a
    /// CASSCF-frozen core orbital and the others, which canonicalisation keeps).
    pub semicanonical_residual: f64,
    /// Largest off-diagonal active `|gamma_tu|` (natural-orbital residual).
    pub natural_orbital_residual: f64,
    /// Spin-free (singlet, spatial orbitals) or spin-orbital (any multiplicity).
    pub convention: SpinConvention,
    /// Spin of every orbital (0 = alpha, 1 = beta); all 0 for `SpinFree`.
    pub spin: Vec<u8>,
}

impl AcReference {
    /// Reads a single-state, closed-shell singlet, **canonicalised** CASSCF or
    /// CASCI record (`CasscfOptions::canonicalise`, the default).
    ///
    /// `core_hamiltonian` is the AO one-electron matrix of the reference SCF
    /// and `integrals` the two-electron source the CASSCF used (exact packed
    /// integrals, Cholesky or RI factors); it only builds `F^I` and `F^A`.
    ///
    /// # Errors
    ///
    /// A state average or several spin blocks (the densities would be an
    /// ensemble -- a different reference with its own AC theory), a non-singlet
    /// root, or a record that was not canonicalised.
    pub fn from_casscf(
        casscf: &CasscfResult,
        core_hamiltonian: &Array2<f64>,
        integrals: &dyn CasscfIntegralSource,
    ) -> Result<Self> {
        ensure!(
            casscf.state_energies.len() == 1 && casscf.ci_blocks.is_empty(),
            "AC needs a single-state reference; this CASSCF averages {} states / {} spin blocks \
             (state-specific AC on state-averaged orbitals is not implemented yet)",
            casscf.state_energies.len(),
            casscf.ci_blocks.len()
        );
        if let Some(&spin) = casscf.state_spin_squared.first() {
            ensure!(
                spin.abs() < SINGLET_SPIN_TOLERANCE,
                "AC is implemented for singlet references; this root has <S^2> = {spin:.6}"
            );
        }
        let orbitals = casscf.molecular_orbitals.clone();
        let n_mo = orbitals.ncols();
        ensure!(
            casscf.orbital_occupations.len() == n_mo,
            "AC needs a canonicalised CASSCF record (natural active, semicanonical inactive/virtual \
             orbitals); run the CASSCF with canonicalise = true"
        );
        let inactive = casscf.inactive_orbitals.clone();
        let active = casscf.active_orbitals.clone();
        let mut is_occupied = vec![false; n_mo];
        for &p in inactive.iter().chain(&active) {
            is_occupied[p] = true;
        }
        let virtual_orbitals: Vec<usize> = (0..n_mo).filter(|&p| !is_occupied[p]).collect();

        let gamma = &casscf.rdms.one_particle;
        let natural_orbital_residual = max_offdiagonal(gamma);
        ensure!(
            natural_orbital_residual < NATURAL_ORBITAL_TOLERANCE,
            "the active density is not diagonal (largest off-diagonal {natural_orbital_residual:.2e}): \
             the CASSCF record is not in natural orbitals"
        );
        // Per-spin occupations from the canonicalised record (2/natural/0).
        let occupations: Vec<f64> = casscf.orbital_occupations.iter().map(|g| 0.5 * g).collect();
        let electrons_f: f64 = casscf.orbital_occupations.iter().sum();
        let electrons = electrons_f.round() as usize;
        ensure!(
            (electrons_f - electrons as f64).abs() < 1.0e-6,
            "the reference holds a non-integer electron count {electrons_f:.8}"
        );

        // F^I and F^A from the CASSCF's own generalised-Fock code.
        let fock_pieces = orbital_gradient(
            &OrbitalGradientInput {
                molecular_orbitals: &orbitals,
                core_hamiltonian,
                ao_eris: integrals,
                inactive: &inactive,
                active: &active,
            },
            gamma,
            &casscf.rdms.two_particle,
        )?;
        let inactive_fock = fock_pieces.inactive_fock;
        let fock = &inactive_fock + &fock_pieces.active_fock;
        let generalised_fock = fock_pieces.generalised_fock;
        let core_hamiltonian_mo = orbitals.t().dot(core_hamiltonian).dot(&orbitals);
        let active_cumulant = cumulant(&casscf.rdms.two_particle, &active, &occupations);

        Ok(Self::assemble(
            orbitals,
            inactive,
            active,
            virtual_orbitals,
            occupations,
            casscf.rdms.two_particle.clone(),
            active_cumulant,
            fock,
            inactive_fock,
            generalised_fock,
            core_hamiltonian_mo,
            casscf.state_energies[0],
            electrons,
            natural_orbital_residual,
        ))
    }

    /// A closed-shell RHF determinant as an AC reference with an empty active
    /// space. Every AC variant must then reduce to its single-reference limit
    /// (AC0 to MP2); this is the
    /// constructor those limits are tested with. `f` is rebuilt from
    /// `integrals` (the AC's own two-electron source) and `rhf.density`.
    pub fn from_rhf(rhf: &RhfResult, integrals: &dyn CasscfIntegralSource) -> Result<Self> {
        let orbitals = rhf.molecular_orbitals.clone();
        let n_mo = orbitals.ncols();
        let n_occ = rhf.occupied_orbitals;
        let inactive: Vec<usize> = (0..n_occ).collect();
        let virtual_orbitals: Vec<usize> = (n_occ..n_mo).collect();
        let mut occupations = vec![0.0; n_mo];
        for &i in &inactive {
            occupations[i] = 1.0;
        }
        let fock_ao = integrals.fock(&rhf.core_hamiltonian, &rhf.density)?;
        let fock = orbitals.t().dot(&fock_ao).dot(&orbitals);
        let core_hamiltonian_mo = orbitals.t().dot(&rhf.core_hamiltonian).dot(&orbitals);
        // Generalised Fock of a closed shell: 2 f on the occupied rows.
        let mut generalised_fock = Array2::<f64>::zeros((n_mo, n_mo));
        for &i in &inactive {
            for q in 0..n_mo {
                generalised_fock[(i, q)] = 2.0 * fock[(q, i)];
            }
        }
        Ok(Self::assemble(
            orbitals,
            inactive,
            Vec::new(),
            virtual_orbitals,
            occupations,
            Array4::zeros((0, 0, 0, 0)),
            Array4::zeros((0, 0, 0, 0)),
            fock.clone(),
            fock,
            generalised_fock,
            core_hamiltonian_mo,
            rhf.total_energy,
            2 * n_occ,
            0.0,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn assemble(
        orbitals: Array2<f64>,
        inactive: Vec<usize>,
        active: Vec<usize>,
        virtual_orbitals: Vec<usize>,
        occupations: Vec<f64>,
        active_two_rdm: Array4<f64>,
        active_cumulant: Array4<f64>,
        fock: Array2<f64>,
        inactive_fock: Array2<f64>,
        generalised_fock: Array2<f64>,
        core_hamiltonian: Array2<f64>,
        reference_energy: f64,
        electrons: usize,
        natural_orbital_residual: f64,
    ) -> Self {
        let mut inactive_virtual_coupling = 0.0_f64;
        for &i in &inactive {
            for &a in &virtual_orbitals {
                inactive_virtual_coupling = inactive_virtual_coupling.max(fock[(i, a)].abs());
            }
        }
        let mut semicanonical_residual = 0.0_f64;
        for block in [&inactive, &virtual_orbitals] {
            for &p in block.iter() {
                for &q in block.iter() {
                    if p != q {
                        semicanonical_residual = semicanonical_residual.max(fock[(p, q)].abs());
                    }
                }
            }
        }
        Self {
            orbitals,
            inactive,
            active,
            virtual_orbitals,
            occupations,
            active_two_rdm,
            active_cumulant,
            fock,
            inactive_fock,
            generalised_fock,
            core_hamiltonian,
            reference_energy,
            electrons,
            inactive_virtual_coupling,
            semicanonical_residual,
            natural_orbital_residual,
            convention: SpinConvention::SpinFree,
            spin: Vec::new(),
        }
        .with_default_spin()
    }

    fn with_default_spin(mut self) -> Self {
        self.spin = vec![0; self.orbitals.ncols()];
        self
    }

    /// Marks the orbitals as spin orbitals with the given spins.
    pub(super) fn into_spin_orbitals(mut self, spin: Vec<u8>) -> Self {
        assert_eq!(spin.len(), self.orbitals.ncols(), "one spin per spin orbital");
        self.convention = SpinConvention::SpinOrbital;
        self.spin = spin;
        self
    }

    pub fn number_of_orbitals(&self) -> usize {
        self.orbitals.ncols()
    }

    /// Spin-summed occupation `g_p = 2 n_p` of an MO (spin-free references).
    pub fn spin_summed_occupation(&self, p: usize) -> f64 {
        2.0 * self.occupations[p]
    }

    /// `gamma_pp` in this reference's convention (`2 n_p` spin-free, `n_p` per
    /// spin orbital).
    pub fn density_occupation(&self, p: usize) -> f64 {
        self.convention.occupation_scale() * self.occupations[p]
    }

    /// Position of `p` in the active list, if `p` is active.
    pub fn active_position(&self, p: usize) -> Option<usize> {
        self.active.iter().position(|&t| t == p)
    }
}

/// `Lambda_tuvw = Gamma_tuvw - (gamma_tu gamma_vw - 1/2 gamma_tw gamma_vu)` with
/// the (diagonal) natural-orbital `gamma`; indices are positions in `active`.
pub(super) fn cumulant(gamma2: &Array4<f64>, active: &[usize], occupations: &[f64]) -> Array4<f64> {
    cumulant_in(gamma2, active, occupations, SpinConvention::SpinFree)
}

/// [`cumulant`] in either convention (`gamma gamma - x gamma gamma`, `x` the
/// convention's exchange factor, `gamma = scale n`).
pub(super) fn cumulant_in(gamma2: &Array4<f64>, active: &[usize], occupations: &[f64], convention: SpinConvention) -> Array4<f64> {
    let scale = convention.occupation_scale();
    let exchange = convention.exchange_factor();
    let spin_summed: Vec<f64> = active.iter().map(|&t| scale * occupations[t]).collect();
    let mut lambda = gamma2.clone();
    for ((t, u, v, w), value) in lambda.indexed_iter_mut() {
        let mut mean_field = 0.0;
        if t == u && v == w {
            mean_field += spin_summed[t] * spin_summed[v];
        }
        if t == w && v == u {
            mean_field -= exchange * spin_summed[t] * spin_summed[v];
        }
        *value -= mean_field;
    }
    lambda
}

fn max_offdiagonal(matrix: &Array2<f64>) -> f64 {
    let mut largest = 0.0_f64;
    for ((i, j), value) in matrix.indexed_iter() {
        if i != j {
            largest = largest.max(value.abs());
        }
    }
    largest
}
