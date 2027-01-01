use anyhow::{bail, ensure, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Determinant {
    pub alpha_bits: u64,
    pub beta_bits: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SpinOrbital {
    pub spatial: usize,
    pub is_alpha: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AppliedDeterminant {
    pub determinant: Determinant,
    pub phase: i8,
}

pub type Annihilation = usize;
pub type Creation = usize;

impl Determinant {
    pub fn new(alpha_bits: u64, beta_bits: u64) -> Self {
        Self {
            alpha_bits,
            beta_bits,
        }
    }

    pub fn electron_count(&self) -> usize {
        self.alpha_bits.count_ones() as usize + self.beta_bits.count_ones() as usize
    }

    pub fn alpha_count(&self) -> usize {
        self.alpha_bits.count_ones() as usize
    }

    pub fn beta_count(&self) -> usize {
        self.beta_bits.count_ones() as usize
    }

    pub fn occupied_spatial_alpha(&self, n_orb: usize) -> Vec<usize> {
        occupied_indices(self.alpha_bits, n_orb)
    }

    pub fn occupied_spatial_beta(&self, n_orb: usize) -> Vec<usize> {
        occupied_indices(self.beta_bits, n_orb)
    }

    pub(crate) fn spin_orbital_occupied(&self, spin_orb: SpinOrbital) -> bool {
        let mask = 1_u64 << spin_orb.spatial;
        if spin_orb.is_alpha {
            self.alpha_bits & mask != 0
        } else {
            self.beta_bits & mask != 0
        }
    }

    pub(crate) fn apply_annihilation(
        self,
        n_orb: usize,
        spin_orbital: usize,
    ) -> Option<AppliedDeterminant> {
        let spin = decode_spin_orbital(n_orb, spin_orbital).ok()?;
        if !self.spin_orbital_occupied(spin) {
            return None;
        }
        let parity = occupied_below(self, n_orb, spin_orbital);
        let phase = if parity % 2 == 0 { 1 } else { -1 };
        let mask = !(1_u64 << spin.spatial);
        let determinant = if spin.is_alpha {
            Determinant::new(self.alpha_bits & mask, self.beta_bits)
        } else {
            Determinant::new(self.alpha_bits, self.beta_bits & mask)
        };
        Some(AppliedDeterminant { determinant, phase })
    }

    pub(crate) fn apply_creation(
        self,
        n_orb: usize,
        spin_orbital: usize,
    ) -> Option<AppliedDeterminant> {
        let spin = decode_spin_orbital(n_orb, spin_orbital).ok()?;
        if self.spin_orbital_occupied(spin) {
            return None;
        }
        let parity = occupied_below(self, n_orb, spin_orbital);
        let phase = if parity % 2 == 0 { 1 } else { -1 };
        let mask = 1_u64 << spin.spatial;
        let determinant = if spin.is_alpha {
            Determinant::new(self.alpha_bits | mask, self.beta_bits)
        } else {
            Determinant::new(self.alpha_bits, self.beta_bits | mask)
        };
        Some(AppliedDeterminant { determinant, phase })
    }
}

pub fn generate_bitstrings(n_orb: usize, n_occ: usize) -> Result<Vec<u64>> {
    ensure!(
        n_orb <= 64,
        "CASCI bitstring generator supports at most 64 spatial orbitals"
    );
    ensure!(
        n_occ <= n_orb,
        "occupation count cannot exceed orbital count"
    );
    if n_occ == 0 {
        return Ok(vec![0]);
    }
    if n_orb == 64 && n_occ == 64 {
        return Ok(vec![u64::MAX]);
    }

    let limit = if n_orb == 64 {
        u64::MAX
    } else {
        1_u64 << n_orb
    };
    let mut bits = (1_u64 << n_occ) - 1;
    let mut out = Vec::new();

    loop {
        if n_orb == 64 || bits < limit {
            out.push(bits);
        } else {
            break;
        }
        let c = bits & bits.wrapping_neg();
        if c == 0 {
            break;
        }
        let r = bits.wrapping_add(c);
        if r == 0 {
            break;
        }
        bits = (((r ^ bits) >> 2) / c) | r;
        if n_orb < 64 && bits >= limit {
            break;
        }
    }

    Ok(out)
}

pub fn generate_determinants(
    n_orb: usize,
    n_alpha: usize,
    n_beta: usize,
) -> Result<Vec<Determinant>> {
    let alpha = generate_bitstrings(n_orb, n_alpha)?;
    let beta = generate_bitstrings(n_orb, n_beta)?;
    let mut determinants = Vec::with_capacity(alpha.len() * beta.len());
    for &a in &alpha {
        for &b in &beta {
            determinants.push(Determinant::new(a, b));
        }
    }
    Ok(determinants)
}

pub(crate) fn decode_spin_orbital(n_orb: usize, spin_orbital: usize) -> Result<SpinOrbital> {
    ensure!(spin_orbital < 2 * n_orb, "spin-orbital index out of range");
    if spin_orbital < n_orb {
        Ok(SpinOrbital {
            spatial: spin_orbital,
            is_alpha: true,
        })
    } else {
        Ok(SpinOrbital {
            spatial: spin_orbital - n_orb,
            is_alpha: false,
        })
    }
}

pub(crate) fn spin_orbital_index(n_orb: usize, spatial: usize, is_alpha: bool) -> usize {
    if is_alpha {
        spatial
    } else {
        n_orb + spatial
    }
}

pub(crate) fn apply_operator_string(
    determinant: Determinant,
    n_orb: usize,
    creations_left_to_right: &[usize],
    annihilations_left_to_right: &[usize],
) -> Option<AppliedDeterminant> {
    let mut current = determinant;
    let mut phase = 1_i8;

    for &orb in annihilations_left_to_right.iter().rev() {
        let applied = current.apply_annihilation(n_orb, orb)?;
        current = applied.determinant;
        phase *= applied.phase;
    }
    for &orb in creations_left_to_right.iter().rev() {
        let applied = current.apply_creation(n_orb, orb)?;
        current = applied.determinant;
        phase *= applied.phase;
    }

    Some(AppliedDeterminant {
        determinant: current,
        phase,
    })
}

fn occupied_below(determinant: Determinant, n_orb: usize, spin_orbital: usize) -> usize {
    if spin_orbital < n_orb {
        let mask = if spin_orbital == 0 {
            0
        } else {
            (1_u64 << spin_orbital) - 1
        };
        (determinant.alpha_bits & mask).count_ones() as usize
    } else {
        let beta_spatial = spin_orbital - n_orb;
        let beta_mask = if beta_spatial == 0 {
            0
        } else {
            (1_u64 << beta_spatial) - 1
        };
        determinant.alpha_bits.count_ones() as usize
            + (determinant.beta_bits & beta_mask).count_ones() as usize
    }
}

fn occupied_indices(bits: u64, n_orb: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for p in 0..n_orb {
        if bits & (1_u64 << p) != 0 {
            out.push(p);
        }
    }
    out
}

pub(crate) fn validate_spin_electrons(n_orb: usize, n_alpha: usize, n_beta: usize) -> Result<()> {
    if n_orb > 64 {
        bail!("CASCI determinant implementation supports at most 64 spatial orbitals");
    }
    ensure!(
        n_alpha <= n_orb,
        "too many alpha electrons for active space"
    );
    ensure!(n_beta <= n_orb, "too many beta electrons for active space");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fixed_occupation_bitstrings_are_generated() -> Result<()> {
        let strings = generate_bitstrings(4, 2)?;
        assert_eq!(
            strings,
            vec![0b0011, 0b0101, 0b0110, 0b1001, 0b1010, 0b1100]
        );
        Ok(())
    }

    #[test]
    fn fermion_operator_sign_is_consistent() {
        let det = Determinant::new(0b0011, 0);
        let moved = apply_operator_string(det, 4, &[2], &[0]).unwrap();
        assert_eq!(moved.determinant.alpha_bits, 0b0110);
        assert_eq!(moved.phase, -1);
    }
}
