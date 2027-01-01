//! The starting point a GW calculation is built on.
//!
//! # Why this exists before anything else
//!
//! GW can begin from six different references -- RHF, UHF, RKS, UKS, ROHF,
//! ROKS -- and every one of them is a different Rust type with differently
//! named fields. Written naively, that difference propagates into the
//! screening, the self-energy and the driver, and each acquires a `match` over
//! six cases.
//!
//! Instead everything downstream sees this one struct, and the difference is
//! resolved once, here.
//!
//! # Two spin channels, always
//!
//! A restricted reference is stored as **two identical spin blocks** rather
//! than as a separate case. The self-energy and the screening are then written
//! once, for two channels, with no spin branch in their inner loops. The cost
//! is a duplicated coefficient matrix; the saving is that
//! `self_energy.rs` never asks what kind of reference it was given.
//!
//! This is also what makes ROHF and ROKS nearly free: an ROHF determinant is a
//! UHF determinant whose two spin blocks happen to share their spatial
//! orbitals, `C_alpha = C_beta`, with different occupations. That is precisely
//! why QuAcK needs no `RO`-prefixed GW routines -- its unrestricted code
//! already covers the case.
//!
//! # The flag that matters
//!
//! `is_kohn_sham` decides whether the quasiparticle equation carries
//! `Sig_x - v_xc`. QuAcK never needs it: its reference list is
//! `RHF UHF GHF ROHF HFB ...`, all Hartree-Fock, and `RG0W0.f90` contains no
//! mention of `Vxc`. Behemoth's most useful starting points are Kohn-Sham, so
//! the flag is carried from the beginning. Getting it wrong does not fail
//! loudly: it shifts every quasiparticle energy by several eV, which reads as
//! physics rather than as a bug.

use anyhow::{bail, ensure, Result};
use ndarray::Array2;

/// Whether the two spin channels are independent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GwSpin {
    /// The channels are identical by construction.
    Restricted,
    /// The channels are independent, including the ROHF/ROKS case where the
    /// coefficients coincide but the occupations do not.
    Unrestricted,
}

/// A converged mean-field reference, in the form GW consumes.
#[derive(Clone, Debug)]
pub struct GwReference {
    pub spin: GwSpin,
    /// Molecular orbital coefficients per spin, `(n_aos, n_orbitals)`.
    pub coefficients: [Array2<f64>; 2],
    /// Orbital energies per spin, one entry per orbital.
    pub orbital_energies: [Vec<f64>; 2],
    /// Occupied orbital count per spin.
    pub occupied: [usize; 2],
    /// True for a Kohn-Sham reference, which needs `Sig_x - v_xc`.
    pub is_kohn_sham: bool,
    /// Exact-exchange fraction of the reference functional; 1.0 for Hartree-Fock.
    pub exact_exchange_fraction: f64,
}

impl GwReference {
    /// A restricted reference, stored as two identical channels.
    ///
    /// Panics on inconsistent input; use [`Self::try_restricted`] to handle it.
    pub fn restricted(
        coefficients: Array2<f64>,
        orbital_energies: Vec<f64>,
        occupied: usize,
        is_kohn_sham: bool,
        exact_exchange_fraction: f64,
    ) -> Self {
        Self::try_restricted(
            coefficients,
            orbital_energies,
            occupied,
            is_kohn_sham,
            exact_exchange_fraction,
        )
        .expect("the restricted GW reference is inconsistent")
    }

    /// A restricted reference, validated.
    pub fn try_restricted(
        coefficients: Array2<f64>,
        orbital_energies: Vec<f64>,
        occupied: usize,
        is_kohn_sham: bool,
        exact_exchange_fraction: f64,
    ) -> Result<Self> {
        let reference = Self {
            spin: GwSpin::Restricted,
            coefficients: [coefficients.clone(), coefficients],
            orbital_energies: [orbital_energies.clone(), orbital_energies],
            occupied: [occupied, occupied],
            is_kohn_sham,
            exact_exchange_fraction,
        };
        reference.validate()?;
        Ok(reference)
    }

    /// An unrestricted reference with independent spin channels.
    pub fn unrestricted(
        coefficients: [Array2<f64>; 2],
        orbital_energies: [Vec<f64>; 2],
        occupied: [usize; 2],
        is_kohn_sham: bool,
        exact_exchange_fraction: f64,
    ) -> Self {
        Self::try_unrestricted(
            coefficients,
            orbital_energies,
            occupied,
            is_kohn_sham,
            exact_exchange_fraction,
        )
        .expect("the unrestricted GW reference is inconsistent")
    }

    /// An unrestricted reference, validated.
    pub fn try_unrestricted(
        coefficients: [Array2<f64>; 2],
        orbital_energies: [Vec<f64>; 2],
        occupied: [usize; 2],
        is_kohn_sham: bool,
        exact_exchange_fraction: f64,
    ) -> Result<Self> {
        let reference = Self {
            spin: GwSpin::Unrestricted,
            coefficients,
            orbital_energies,
            occupied,
            is_kohn_sham,
            exact_exchange_fraction,
        };
        reference.validate()?;
        Ok(reference)
    }

    /// A restricted-open-shell reference: one set of spatial orbitals, two
    /// occupations.
    ///
    /// This is the shape ROHF and ROKS arrive in. It produces an
    /// [`GwSpin::Unrestricted`] reference whose coefficient blocks happen to be
    /// equal, which is all the unrestricted GW machinery needs -- and the
    /// reason QuAcK has `R`, `U` and `G` prefixed routines but no `RO` ones.
    ///
    /// **The caller supplies the orbital energies.** Neither `RohfResult` nor
    /// the ROKS solution carries an `orbital_energies` field: ROHF exposes
    /// `alpha_fock`, `beta_fock` and `effective_fock`, and ROKS is microstate
    /// based with `shell_focks`. The spin-resolved diagonal
    /// `e_p^sigma = (C^T F_sigma C)_pp` is the right choice here, because the
    /// unrestricted self-energy needs alpha and beta energies separately -- but
    /// which Fock matrix is *canonical* for an open-shell reference is a real
    /// decision, so this constructor refuses to make it silently.
    pub fn try_restricted_open_shell(
        coefficients: Array2<f64>,
        orbital_energies: [Vec<f64>; 2],
        occupied: [usize; 2],
        is_kohn_sham: bool,
        exact_exchange_fraction: f64,
    ) -> Result<Self> {
        Self::try_unrestricted(
            [coefficients.clone(), coefficients],
            orbital_energies,
            occupied,
            is_kohn_sham,
            exact_exchange_fraction,
        )
    }

    /// Orbitals per spin channel; both channels carry the same count.
    pub fn orbitals(&self) -> usize {
        self.coefficients[0].ncols()
    }

    /// Atomic orbitals.
    pub fn atomic_orbitals(&self) -> usize {
        self.coefficients[0].nrows()
    }

    /// Virtual orbital count per spin.
    pub fn virtuals(&self) -> [usize; 2] {
        let orbitals = self.orbitals();
        [orbitals - self.occupied[0], orbitals - self.occupied[1]]
    }

    /// Dimension of the particle-hole space per spin, `n_occupied * n_virtual`.
    ///
    /// The restricted screening problem uses channel 0 alone; the unrestricted
    /// one uses their sum. Both are read from here rather than recomputed.
    pub fn particle_hole_dimension(&self) -> [usize; 2] {
        let virtuals = self.virtuals();
        [
            self.occupied[0] * virtuals[0],
            self.occupied[1] * virtuals[1],
        ]
    }

    fn validate(&self) -> Result<()> {
        let (rows, orbitals) = self.coefficients[0].dim();
        ensure!(
            rows > 0 && orbitals > 0,
            "a GW reference needs a non-empty coefficient matrix"
        );
        for spin in 0..2 {
            let (spin_rows, spin_orbitals) = self.coefficients[spin].dim();
            if spin_rows != rows || spin_orbitals != orbitals {
                bail!(
                    "the two spin channels have different coefficient shapes: \
                     ({rows}, {orbitals}) and ({spin_rows}, {spin_orbitals})"
                );
            }
            if self.orbital_energies[spin].len() != orbitals {
                bail!(
                    "spin channel {spin} has {orbitals} orbitals but {} orbital energies",
                    self.orbital_energies[spin].len()
                );
            }
            if self.occupied[spin] == 0 || self.occupied[spin] >= orbitals {
                bail!(
                    "spin channel {spin} has {} occupied orbitals out of {orbitals}; GW needs \
                     both an occupied and a virtual space",
                    self.occupied[spin]
                );
            }
            if self.orbital_energies[spin].iter().any(|e| !e.is_finite()) {
                bail!("spin channel {spin} carries a non-finite orbital energy");
            }
        }
        ensure!(
            (0.0..=1.0).contains(&self.exact_exchange_fraction),
            "the exact-exchange fraction must lie in [0, 1]"
        );
        Ok(())
    }
}
