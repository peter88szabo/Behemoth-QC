//! Long-range correction for a truncated Lennard-Jones sum.
//!
//! Cutting the Lennard-Jones interaction at `r_c` drops every pair beyond it,
//! and beyond `r_c` the interaction is almost purely the attractive `-r^-6`
//! tail. Dropping it makes the liquid less cohesive than the force field
//! says, and a constant-pressure box expands to compensate. For water at a
//! 6 Angstrom cutoff the missing pressure is about 80 bar; at 9 Angstrom,
//! about 25. Both are small next to the ideal-gas term but not next to the
//! error bar of a published density, which is why every force-field
//! validation in the literature includes this term.
//!
//! The correction assumes the pair distribution is uniform beyond the cutoff,
//! `g(r) = 1`, and integrates the tail analytically:
//!
//! ```text
//! E_tail = (8 pi / V) sum_{i<j} eps_ij [ sigma_ij^12 / (9 r_c^9) - sigma_ij^6 / (3 r_c^3) ]
//! ```
//!
//! summed over every pair of Lennard-Jones sites in the box, with the same
//! mixing rule the direct sum uses. This is OpenMM's
//! `calcDispersionCorrection` without its grouping of identical sites into
//! classes, which is a saving that the sizes here do not need: the sum is
//! quadratic in the site count but has no distance in it, so a thousand
//! sites cost a million multiplications once per force evaluation, against
//! the cell-list walk that dominates everything else.
//!
//! It depends on the volume and on nothing else about the configuration, so
//! it contributes no force -- but it does contribute to the energy change of
//! a barostat's volume move, which is precisely where it matters.

use std::f64::consts::PI;

/// The tail energy for `sites` -- each a `(sigma, epsilon)` -- in a box of
/// `volume` with the direct sum cut at `cutoff`.
///
/// `mix(i, j)` returns the mixed `(sigma, epsilon)` for the pair of site
/// indices, so a solute-solvent pair can follow one rule and a solvent-solvent
/// pair another, exactly as the direct sum does. Sites with zero epsilon
/// contribute nothing and can be included freely.
pub fn dispersion_tail_energy<M>(sites: &[(f64, f64)], mix: M, cutoff: f64, volume: f64) -> f64
where
    M: Fn(usize, usize) -> (f64, f64),
{
    if sites.is_empty() || cutoff <= 0.0 || volume <= 0.0 {
        return 0.0;
    }
    let rc3 = cutoff * cutoff * cutoff;
    let rc9 = rc3 * rc3 * rc3;
    let mut sum = 0.0;
    for i in 0..sites.len() {
        if sites[i].1 == 0.0 {
            continue;
        }
        for j in (i + 1)..sites.len() {
            if sites[j].1 == 0.0 {
                continue;
            }
            let (sigma, epsilon) = mix(i, j);
            let s3 = sigma * sigma * sigma;
            let s6 = s3 * s3;
            let s12 = s6 * s6;
            sum += epsilon * (s12 / (9.0 * rc9) - s6 / (3.0 * rc3));
        }
    }
    8.0 * PI / volume * sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// For one kind of site the pair sum collapses to the textbook
    /// `(8/3) pi N rho eps sigma^3 [ (1/3)(sigma/rc)^9 - (sigma/rc)^3 ]`
    /// (Allen and Tildesley), with `N(N-1)/2` pairs standing in for
    /// `N^2/2`. Getting the prefactor right is the whole content of the term.
    #[test]
    fn a_single_site_type_reduces_to_the_textbook_formula() {
        let n = 200usize;
        let (sigma, epsilon) = (3.165, 0.1554);
        let cutoff = 9.0;
        let volume = 6000.0;
        let sites = vec![(sigma, epsilon); n];
        let computed = dispersion_tail_energy(&sites, |_, _| (sigma, epsilon), cutoff, volume);

        let pairs = (n * (n - 1) / 2) as f64;
        let s3 = sigma.powi(3);
        let expected = 8.0 * PI / volume * pairs * epsilon * (s3 * s3 * s3 * s3 / (9.0 * cutoff.powi(9)) - s3 * s3 / (3.0 * cutoff.powi(3)));
        assert!((computed - expected).abs() < 1e-12 * expected.abs(), "{computed} vs {expected}");
        assert!(computed < 0.0, "the tail of an attractive well lowers the energy");
    }

    /// Sites without a well -- hydrogens in most models -- must not enter,
    /// whatever the mixing rule would have made of them.
    #[test]
    fn sites_with_no_well_contribute_nothing() {
        let sites = vec![(3.0, 0.1), (0.0, 0.0), (3.0, 0.1), (1.0, 0.0)];
        let with = dispersion_tail_energy(&sites, |i, j| (0.5 * (sites[i].0 + sites[j].0), (sites[i].1 * sites[j].1).sqrt()), 8.0, 1000.0);
        let without = dispersion_tail_energy(&sites[..1].iter().chain(&sites[2..3]).cloned().collect::<Vec<_>>(), |_, _| (3.0, 0.1), 8.0, 1000.0);
        assert!((with - without).abs() < 1e-15);
    }

    /// The term scales as `1/V`, which is what makes it matter to a barostat:
    /// a 1% volume increase raises the energy by 1% of the (negative) tail.
    #[test]
    fn the_tail_scales_inversely_with_volume() {
        let sites = vec![(3.0, 0.2); 50];
        let e1 = dispersion_tail_energy(&sites, |_, _| (3.0, 0.2), 8.0, 1000.0);
        let e2 = dispersion_tail_energy(&sites, |_, _| (3.0, 0.2), 8.0, 2000.0);
        assert!((e1 - 2.0 * e2).abs() < 1e-12 * e1.abs());
    }
}
