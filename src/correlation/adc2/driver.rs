//! Energy and analytical nuclear response of neutral ADC(2).
//! See Schirmer, Phys. Rev. A 26, 2395 (1982), DOI 10.1103/PhysRevA.26.2395,
//! and Tew, Hättig and Graf, PCCP 21, 14063 (2019), Sec. 2.2 and
//! Eq. (20), DOI 10.1039/C8CP06952B. The common second-order driver
//! handles the reference, RI factors, orbital Z vector, CPHF and root
//! tracking. The ADC recording has no ground singles or multipliers.
use super::{Adc2Gradient, Adc2Hessian, Adc2Options, Adc2Result};
use crate::correlation::cc2::{self, Theory};
use crate::hamiltonian::hartree_fock::{RhfOptions, RhfResult};
use crate::molecule::Molecule;
use anyhow::Result;

/// Evaluate E_RHF + E_MP2 + omega in hartree for an isolated root, or
/// omit omega for a ground-state calculation. All reported excitation
/// energies refer to the same scaled MP2 ground energy.
pub fn closed_shell_adc2(
    mol: &Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &Adc2Options,
) -> Result<Adc2Result> {
    cc2::energy(mol, hf, o, &opt.response, Theory::Adc2(opt.scaling))
}

/// Total energy gradient in Eh/bohr with orbital relaxation and a
/// spin-summed relaxed AO density. The fitted interaction and frozen
/// core (if any) vary with the centres in the same way as in the energy.
pub fn closed_shell_adc2_gradient(
    mol: &mut Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &Adc2Options,
) -> Result<Adc2Gradient> {
    cc2::gradient(mol, hf, o, &opt.response, Theory::Adc2(opt.scaling))
}

/// Analytical Cartesian Hessian in Eh/bohr^2 and mixed nuclear/field
/// dipole derivatives in atomic units. Requires an isolated scalar root
/// without an intruder in the folded doubles denominators.
pub fn closed_shell_adc2_hessian(
    mol: &mut Molecule,
    hf: &RhfResult,
    o: &RhfOptions,
    opt: &Adc2Options,
) -> Result<Adc2Hessian> {
    cc2::hessian(mol, hf, o, &opt.response, Theory::Adc2(opt.scaling))
}
