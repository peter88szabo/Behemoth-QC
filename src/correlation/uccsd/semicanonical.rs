//! Semicanonical orbitals of an open-shell determinant, for (T).
//!
//! (T) takes its denominators from the Fock diagonal, which is exact only
//! when the occupied-occupied and virtual-virtual Fock blocks of each spin
//! are diagonal. ROHF orbitals are not semicanonical: rotating the correlated
//! occupied and the virtual orbitals of each spin among themselves so that
//! those blocks become diagonal leaves the determinant, its energy and the
//! CCSD energy unchanged, and is the orbital choice of the standard
//! ROHF-CCSD(T) (Watts, Gauss, Bartlett, JCP 98, 8718 (1993)). The frozen core
//! is not rotated, so the frozen orbitals stay those of the CCSD; MRCC instead
//! semicanonicalises before freezing (its `rohftype=semicanonical`). A UHF
//! determinant is already canonical, and the rotation is the identity up to
//! round-off and the order of degenerate orbitals.

use anyhow::Result;
use ndarray::s;
use ndarray_linalg::{Eigh, UPLO};

use super::reference::OpenShellReference;

impl OpenShellReference {
    /// The same determinant in semicanonical orbitals; the lowest `frozen`
    /// orbitals of each spin are left as they are.
    pub fn semicanonical(&self, frozen: usize) -> Result<Self> {
        let mut out = self.clone();
        for spin in 0..2 {
            let c = &self.coefficients[spin];
            let fock = c.t().dot(&self.fock_ao[spin]).dot(c);
            let (nocc, nmo) = (self.electrons[spin], c.ncols());
            for range in [frozen.min(nocc)..nocc, nocc..nmo] {
                if range.len() < 2 {
                    continue;
                }
                let block = fock.slice(s![range.clone(), range.clone()]).to_owned();
                let (_, rotation) = block.eigh(UPLO::Upper)?;
                let rotated = c.slice(s![.., range.clone()]).dot(&rotation);
                out.coefficients[spin].slice_mut(s![.., range]).assign(&rotated);
            }
        }
        Ok(out)
    }
}
