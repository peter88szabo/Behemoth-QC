//! Numerical checks shared by the restricted and unrestricted (T) drivers.
//!
//! In a diagonal occupied and virtual Fock basis the triples denominator is
//! D = εᵢ + εⱼ + εₖ − εₐ − εᵦ − ε𝒸 in Eh. The connected and disconnected
//! numerators vanish for a forbidden spin triple. Such triples must be
//! excluded *before* division. A zero numerator on an allowed triple, on
//! the other hand, cannot define a value for 0/0.
//!
//! See Raghavachari et al., Chem. Phys. Lett. 157, 479 (1989),
//! <https://doi.org/10.1016/S0009-2614(89)87395-6>, and the semicanonical
//! open-shell formulation of Watts, Gauss and Bartlett, J. Chem. Phys. 98,
//! 8718 (1993), <https://doi.org/10.1063/1.464480>. No shift is applied.

use anyhow::{ensure, Result};

/// Diagnostics for the active orbitals actually used by (T). All entries
/// are in hartree. Frozen orbitals do not enter these extrema.
#[derive(Clone, Copy, Debug, Default)]
pub struct TriplesDiagnostics {
    /// Minimum |D| over all Pauli-allowed spin triples, or `None` when
    /// there are fewer than three appropriate holes or particles.
    pub minimum_absolute_denominator: Option<f64>,
    /// Lowest virtual minus highest occupied Fock diagonal in α and β.
    /// An empty occupied or virtual space has no gap for that spin.
    pub orbital_gaps: [Option<f64>; 2],
    /// Values of |D| at or below this numerical floor are rejected.
    pub denominator_tolerance: f64,
}

impl TriplesDiagnostics {
    /// Inspect the active Fock diagonals before the first triples division.
    /// For RHF supply the same occupied and virtual slices for both spins.
    /// Repeating a spatial index twice then means opposite spins. Three
    /// repetitions are impossible. In UCCSD the diagonals are those after
    /// semicanonicalisation within each spin and occupation block.
    ///
    /// The absolute 10⁻¹² Eh floor follows the project's MP2 default. A
    /// sequence of five additions/subtractions can accumulate roundoff of
    /// order (2 + 3 + 4 + 5 + 6) u max|ε|, where u is half machine epsilon.
    /// Allow for regrouping in the two restricted loops as well. This is a
    /// numerical resolution check, not a bound on the error of perturbation
    /// theory for a small gap.
    pub(crate) fn check(occupied: [&[f64]; 2], virtuals: [&[f64]; 2]) -> Result<Self> {
        let mut scale = 0.0_f64;
        for &e in occupied.iter().chain(&virtuals).copied().flatten() {
            // The six-term sum and the restricted multiplicity (at most
            // six) must fit, including intermediate sums and roundoff.
            ensure!(
                e.is_finite() && e.abs() <= f64::MAX / 64.0,
                "(T) cannot form finite denominators from orbital energy {e:e} Eh"
            );
            scale = scale.max(e.abs());
        }
        let denominator_tolerance = 1.0e-12 + 32.0 * f64::EPSILON * scale;

        // Only copies of the eigenvalues are sorted. No MO or amplitude
        // changes its index, even for an inverted reference.
        let occ = occupied.map(|d| {
            let mut values = d.to_vec();
            values.sort_unstable_by(|a, b| b.total_cmp(a));
            values
        });
        let vir = virtuals.map(|d| {
            let mut values = d.to_vec();
            values.sort_unstable_by(f64::total_cmp);
            values
        });
        let orbital_gaps = [0, 1].map(|s| Some(vir[s].first()? - occ[s].first()?));
        let mut minimum = None;
        for (pair, odd, name) in [
            (0, 0, "alpha-alpha-alpha"),
            (1, 1, "beta-beta-beta"),
            (0, 1, "alpha-alpha-beta"),
            (1, 0, "beta-beta-alpha"),
        ] {
            if let Some(value) =
                closest_denominator(&occ[pair], &vir[pair], &occ[odd], &vir[odd], pair == odd)
            {
                if minimum.is_none_or(|(best, _)| value < best) {
                    minimum = Some((value, name));
                }
            }
        }
        if let Some((value, name)) = minimum {
            ensure!(
                value > denominator_tolerance,
                "singular or near-zero (T) denominator in {name}, minimum |D| = {value:.12e} Eh, \
                 numerical floor = {denominator_tolerance:.12e} Eh. Check the occupied/virtual \
                 ordering and reference state. No triples energy is defined at this resolution."
            );
        }
        Ok(Self {
            minimum_absolute_denominator: minimum.map(|(value, _)| value),
            orbital_gaps,
            denominator_tolerance,
        })
    }

    /// Show the denominator test and warn about an inverted orbital space.
    /// A negative gap is possible e.g. for a deliberately followed state.
    /// The finite, signed denominator is retained without reoccupying MOs.
    pub(crate) fn report(&self) {
        if let Some(minimum) = self.minimum_absolute_denominator {
            println!("    minimum |D| for (T)      {minimum:>19.10e} Eh");
        } else {
            println!("    (T) has no Pauli-allowed triples");
        }
        for (spin, gap) in ["alpha", "beta"].into_iter().zip(self.orbital_gaps) {
            if let Some(gap) = gap {
                if gap <= 0.0 {
                    println!(
                        "    WARNING — {spin} active virtual–occupied gap {gap:.6e} Eh. \
                         Check the occupation and the validity of (T) for this reference."
                    );
                }
            }
        }
    }
}

/// Find the closest denominator for a spin sector. The first two indices
/// always have the same spin. The last must be distinct from both only
/// when all three spins agree. `o` and `p` descend, `v` and `q` ascend.
///
/// The largest signed D uses the highest allowed occupied and lowest
/// allowed virtual levels. If that value is nonpositive it is also the
/// closest to zero. This constant-time branch covers Aufbau references.
/// For inverted levels cancellation can occur in the interior. For each
/// five-index choice, search the sorted last virtual slice for the two
/// values bracketing the pole. This avoids allocating any triple lists
/// or adding a branch to the production O(o³v³) contractions.
fn closest_denominator(o: &[f64], v: &[f64], p: &[f64], q: &[f64], same: bool) -> Option<f64> {
    let last = if same { 2 } else { 0 };
    let largest =
        (o.first()? + o.get(1)? + p.get(last)?) - (v.first()? + v.get(1)? + q.get(last)?);
    if largest <= 0.0 {
        return Some(largest.abs());
    }

    let mut best = largest;
    for i in 1..o.len() {
        for j in 0..i {
            let third = if same { &p[..j] } else { p };
            for &k in third {
                let occupied = o[i] + o[j] + k;
                for a in 1..v.len() {
                    for b in 0..a {
                        let candidates = if same { &q[..b] } else { q };
                        let target = occupied - v[a] - v[b];
                        let pos = candidates.partition_point(|&c| c < target);
                        for &c in
                            &candidates[pos.saturating_sub(1)..(pos + 1).min(candidates.len())]
                        {
                            best = best.min((target - c).abs());
                            if best == 0.0 {
                                return Some(0.0);
                            }
                        }
                    }
                }
            }
        }
    }
    Some(best)
}

/// Reject a non-finite increment or an overflowing sum in either energy
/// convention before the driver returns or prints a triples result. All
/// values are in Eh, and `total` already includes the reference energy.
pub(crate) fn check_triples_energy(correlation: f64, total: f64, increment: f64) -> Result<()> {
    ensure!(
        increment.is_finite()
            && (correlation + increment).is_finite()
            && (total + increment).is_finite(),
        "non-finite perturbative triples correction or corrected energy in Eh. \
         CCSD correlation {correlation:e}, total {total:e}, (T) {increment:e}"
    );
    Ok(())
}
