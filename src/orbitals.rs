use anyhow::{anyhow, bail, Result};
use ndarray::Array2;

use crate::molecule::Molecule;
use crate::solver::eht_gendiag;

/// Generic result of a one-electron (tight-binding / EHT-like) calculation:
/// solve `H C = S C diag(e)` and fill occupations from `(charge, multiplicity)`.
#[derive(Debug, Clone)]
pub struct OrbitalSolution {
    pub overlap: Array2<f64>,
    pub hamiltonian: Array2<f64>,
    pub mo_energies: Vec<f64>,
    pub mo_coeffs: Array2<f64>, // rows = AOs, cols = MOs
    pub mo_occ: Vec<u8>,        // total occupancy per MO: 0,1,2
    pub nelec: usize,
    pub nalpha: usize,
    pub nbeta: usize,
}

impl Molecule {
    /// Explicit electrons: sum of ionic charges (Z minus ECP core) minus charge.
    /// Ghost centres contribute neither a core potential nor electrons.
    pub fn electron_count(&self) -> Result<usize> {
        let zsum = self.atom.iter().map(|a| a.effective_nuclear_charge() as isize).sum::<isize>();
        let nelec = zsum - self.charge;
        if nelec < 0 {
            bail!(
                "invalid electron count: sum(Z_eff)={} charge={} -> nelec={}",
                zsum,
                self.charge,
                nelec
            );
        }
        Ok(nelec as usize)
    }

    pub fn spin_partition(&self, nelec: usize) -> Result<(usize, usize)> {
        if self.multi == 0 {
            bail!("multiplicity must be >= 1");
        }
        let unpaired = self.multi - 1; // 2S = multiplicity - 1
        if unpaired > nelec {
            bail!(
                "multiplicity {} inconsistent with nelec={}",
                self.multi,
                nelec
            );
        }
        if (nelec + unpaired) % 2 != 0 {
            bail!(
                "multiplicity {} inconsistent with nelec={} (nelec + (2S) must be even)",
                self.multi,
                nelec
            );
        }
        let nalpha = (nelec + unpaired) / 2;
        let nbeta = nelec - nalpha;
        Ok((nalpha, nbeta))
    }

    pub fn fill_occupations(norb: usize, nalpha: usize, nbeta: usize) -> Result<Vec<u8>> {
        if nalpha > norb || nbeta > norb {
            bail!(
                "not enough orbitals to place electrons: norb={} nalpha={} nbeta={}",
                norb,
                nalpha,
                nbeta
            );
        }
        let mut occ = vec![0u8; norb];
        for i in 0..norb {
            let mut o = 0u8;
            if i < nbeta {
                o += 1;
            }
            if i < nalpha {
                o += 1;
            }
            occ[i] = o;
        }
        Ok(occ)
    }

    /// Generic one-electron solve:
    /// - solves `H C = S C diag(e)` (generalized symmetric eigenproblem)
    /// - fills occupations from `charge` and `multi`
    /// - stores `moenergy`, `moocc`, `mocoeff` on the `Molecule`
    pub fn solve_one_electron(
        &mut self,
        hamiltonian: Array2<f64>,
        overlap: Array2<f64>,
        tol: f64,
    ) -> Result<OrbitalSolution> {
        let nelec = self.electron_count()?;
        let (nalpha, nbeta) = self.spin_partition(nelec)?;

        let (mo_energies, mo_coeffs) = eht_gendiag::gendiag_lowdin(&hamiltonian, &overlap, tol)?;

        if mo_energies.len() != mo_coeffs.nrows() {
            return Err(anyhow!(
                "unexpected eigen-solver output: energies={} coeff_rows={}",
                mo_energies.len(),
                mo_coeffs.nrows()
            ));
        }

        let norb = mo_energies.len();
        let mo_occ = Self::fill_occupations(norb, nalpha, nbeta)?;

        self.moenergy = mo_energies.clone();
        self.moocc = mo_occ.clone();
        self.mocoeff = mo_coeffs.iter().copied().collect();

        Ok(OrbitalSolution {
            overlap,
            hamiltonian,
            mo_energies,
            mo_coeffs,
            mo_occ,
            nelec,
            nalpha,
            nbeta,
        })
    }
}
